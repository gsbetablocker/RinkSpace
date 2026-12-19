"""Fixed native pixels and independent checks for a common, regenerated physical layout."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from ..session import ptz_bundle as ba, ptz_joint as pj, ptz_line_fit as lf,ptz_parallax as pa,ptz_shift as ps
from ..session.ptz_experiment import save_arrays
from . import ptz_circle_metric as mt,ptz_circle_views as cv
from .ptz_audit import save_json
from .ptz_inputs import digest,read,require
from .ptz_reconstruction import seed_camera
from .ptz_replay import arrays

LINE,REMOTE,ARC,HISTORY,CORNER,BOARD = range(6)


def overlay_pixels(z,boxes):
    """Mark direct addresses and full sampling windows, including scans at an offset.

    Only auxiliary raw-image measurements are admitted through this gate.
    The registered rows and their original scores are left intact.
    """
    from .ptz_profiles import footprint
    if not len(z["base"]) or boxes is None:
        empty=np.zeros(len(z["base"]),bool)
        return empty,empty
    b=np.asarray(boxes,float)
    require(b.ndim==2 and b.shape[1]==4 and len(b)>0 and np.isfinite(b).all()
            and (b[:,:2]>=0.).all() and (b[:,2:]<=[1920.,1080.]).all()
            and (b[:,2:]>b[:,:2]).all(),"invalid mask for broadcast graphics")
    n=z["n"]
    uv=z["uv"]
    k=z["kind"]
    scan=(k==LINE)|(k==REMOTE)|(k==ARC)
    centre=uv.copy()
    centre[scan]-=n[scan]*z["base"][scan,None]
    extent=abs(n)*32.+abs(n[:,::-1])*7.+2.
    extent[k==CORNER]=24.
    point=footprint(uv,0,b)
    return point,point|footprint(centre,extent,b)


def sites(out,metric,name,item,arc,ids):
    pg,k,m,primary,w,f,c,sha = item
    labels = np.array([f.paths[key]["label"] for key in f.keys])
    lookup = {h:j for j,h in enumerate(labels)}
    parts=[]
    def record(kind,label,frame,uv,normal,xyz,id_,e,*,direct=True,confirmed=False,shift=0.,angle=False):
        n=len(frame)
        def vec(x,dtype):
            return np.broadcast_to(np.array(x,dtype=dtype),(n,))
        parts.append(dict(kind=vec(kind,np.uint8),label=label,frame=frame,pts=c.pts[frame],
                          uv=uv,n=normal,xyz=xyz,id=id_,base=e,direct=vec(direct,bool),
                          confirmed=vec(confirmed,bool),shift=vec(shift,float),angle=vec(angle,bool)))

    path=out/"scan"/"clean"/name
    if path.is_file():
        z=arrays(path)
        require(np.array_equal(z["clock"],c.pts),"line clock")
        record(np.where(z["metric"],LINE,REMOTE),z["labels"][z["label"]],z["frame"],z["obs"],z["norm"],
               z["world"],z["idx"],z["px"],angle=z["aligned"])
    if len(ids):
        frame=np.searchsorted(c.pts,arc["pts"][ids])
        require(np.array_equal(c.pts[frame],arc["pts"][ids]),"arc clock")
        label=arc["label"][ids]
        param = np.array([f.paths[f.keys[lookup[l]]]["parameters"][:4] for l in label])
        a = arc["sector"][ids]*2*np.pi/cv.ANGLES
        xyz=param[:,:3].copy()
        xyz[:,:2]+=np.c_[np.cos(a),np.sin(a)]*param[:,3,None]
        record(ARC,label,frame,arc["uv"][ids],arc["normal"][ids],xyz,ids,arc["px"][ids,0])
    path=out/"arc_review"/name
    if path.is_file():
        with np.load(path) as packet:
            z={h:packet[h] for h in ("idx","labels","frame","pts","uv","norm","xyz","base","camera")}
        t=arrays(out/"arc_review"/"checks"/name)
        require(str(z["camera"])==sha and np.array_equal(z["idx"],t["idx"])
                and np.array_equal(c.pts[z["frame"]],z["pts"]),"historic arc clock")
        record(HISTORY,z["labels"],z["frame"],z["uv"],z["norm"],z["xyz"],z["idx"],z["base"],
               direct=t["clean"],confirmed=t["corroborated"],shift=t["shift"])
    path=metric/"panels"/name
    if path.is_file():
        require(digest(path)==read(metric/"panels"/"scans.json")[name],"corner source")
        data=arrays(path)
        pairs=mt.panel_corners(data) if len(data["pts"]) else []
        if pairs:
            i,delta=map(np.asarray,zip(*pairs))
            fr=data["frame"][i]
            require(np.array_equal(data["pts"][i],c.pts[fr]),"panel clock")
            pid=data["label"][i]
            xyz=data["params"][pid,0]
            record(CORNER,np.repeat(data["labels"][pid],2),np.repeat(fr,2),
                   np.repeat(data["corner"][i]+delta,2,axis=0),np.tile(np.eye(2),(len(i),1)),
                   np.repeat(xyz,2,axis=0),np.repeat(pid,2),delta.ravel())
    if not parts:return
    result={h:np.concatenate([p[h] for p in parts]) for h in parts[0]}
    from .ptz_geometry import on_ice
    j=np.flatnonzero(np.isin(result["kind"],[ARC,HISTORY]))
    result["branch"]=np.full(len(result["frame"]),np.inf)
    if len(j):
        ice,inv=on_ice(f.core,c,result["frame"][j],result["uv"][j])
        centre=np.array([f.paths[f.keys[lookup[h]]]["parameters"][:2] for h in result["label"][j]])
        result["branch"][j]=cv.branch_distance(ice,inv,centre,result["n"][j])
    return result


def chart(ctx,cfg,item):
    pg,k,m,primary,w,f,c,sha=item
    v=dict(w,circle_labels=cfg["labels"],faceoff=cfg["faceoff"])
    b=SimpleNamespace(c=c,w=v,f=f,core=f.core,units=ba.lateral_scales(w["metres"]))
    sc=lf.extended(pa.ring_directions(b,ctx[3]["targets"]),w["metres"],cfg)
    delta=np.zeros(pj.NC+sc.directions.shape[1])
    if primary:
        b.c=seed_camera(w,k)
        with np.load(ctx[5]/pg/(k+"_packet.npz")) as z:
            rig=z["rig"].copy()
        if (pg,k) in ctx[2]:
            rig[37]=c.rig[37]
        b.c=replace(b.c,rig=rig)
        with np.load(ctx[-1]/"fit"/pg/(k+".npz")) as z:
            x=z["delta"]
        delta[:len(x)]=x
    fx=np.exp(np.clip(b.c.ctrl[:,2],-700.,700.))
    b.mag=np.c_[fx,fx,np.full(len(fx),800.)]
    require(np.allclose(ba.mount(b.c.rig,b.units*delta[:pj.NC]),c.rig,rtol=0,atol=1.e-10)
            and np.array_equal(b.c.pts,c.pts),"different camera origin")
    return b,sc,delta


def parametric(sc,delta,core,board,labels):
    """Native derivatives include shared nodes, offsets, widths, and moving endpoints."""
    spec={p["label"]:p for p in sc.raw["paths"]}
    origin=sc.values+sc.directions@delta
    options=sc.raw["shared_geometry_options"]
    for label in labels:
        code=spec[label]["generated_code"]
        def get(a):
            return core.shared_geometry(board,a[6:161],code,options=options)
        kind,params=get(origin)
        require(kind in (0,1),"unhandled marking")
        N=6 if kind==0 else 4
        jac=np.empty((N,len(delta)))
        for j,d in enumerate(sc.directions.T):
            jac[:,j]=(np.asarray(get(origin+.01*d)[1][:N])-np.asarray(get(origin-.01*d)[1][:N]))/.02
        yield label,kind,np.array(params[:N]),jac


def field_jacobian(z,J,sc,delta,f):
    A=np.zeros((len(J),len(delta)))
    if not len(J):return A
    families=np.unique(z["label"][z["kind"]<CORNER])
    for h,kind,v,D in parametric(sc,delta,f.core,f.board,families):
        i=np.flatnonzero((z["label"]==h)&(z["kind"]<CORNER))
        loc=z["xyz"][i]
        if kind==0:
            ab=v[3:]-v[:3]
            s=(loc-v[:3])@ab/(ab@ab)
            require(np.allclose(v[:3]+s[:,None]*ab,loc,atol=1.e-9,rtol=0),"inconsistent line station")
            A[i]=(J[i]@D[:3])*(1-s[:,None])+(J[i]@D[3:])*s[:,None]
        else:
            unit=(loc-v[:3])/v[3]
            require(np.max(abs(np.linalg.norm(unit,axis=1)-1))<1.e-6,"inconsistent circle station")
            A[i]=J[i]@D[:3]+np.sum(J[i]*unit,axis=1)[:,None]*D[3]
    if getattr(sc,"plane_basis",None) is not None:
        i=z.get("ice",z["kind"]<CORNER)
        A[i,-2:]=J[i,2,None]*np.c_[np.ones(i.sum()),z["xyz"][i,1]]*sc.plane_basis
    A[abs(A)<1.e-9]=0
    return A



def response(z,b,c,sc,delta,metres):
    """Sparse derivative at any physical camera with the same measured pixels."""
    n=len(z["frame"])
    errors=[];matrices=[];jac=[]
    for lo in range(0,n,54000):
        sl=slice(lo,lo+54000)
        def error(cam):
            p=cam.project(b.f.core,z["frame"][sl],z["xyz"][sl])
            require((p["status"]==0).all(),"invalid diagnostic projection")
            return np.sum(z["n"][sl]*(z["uv"][sl]-p["uv"]),1)
        e,A=ps.local_jacobian(b,c,delta[:pj.NC],z["frame"][sl],error)
        v=c.project(b.f.core,z["frame"][sl],z["xyz"][sl],jac=True)
        J=-np.einsum("ni,nij->nj",z["n"][sl],v["jacobian_xyz"])
        errors.append(e)
        matrices.append(A)
        jac.append(J)
    J=np.concatenate(jac)
    B=field_jacobian(z,J,sc,delta[pj.NC:],b.f)
    return np.concatenate(errors),sparse.hstack((sparse.vstack(matrices),B),format="csr"),J/(metres*100)

def derivative_values(ctx,cfg,item,out,metric,arc,ids,*,native=False,extend=False):
    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    if native:
        z=arrays(out/("neighbours" if extend else "native")/name)
        require(str(z["source"])==sha and str(z["source_sha256"])==w["source_sha256"]
                and np.array_equal(z["clock"],c.pts) and np.array_equal(z["tb"],w["tb"]),"wrong dense source")
        if len(z["base"]):
            require(np.array_equal(z["pts"],c.pts[z["frame"]]),"native location time")
            for h in ("source","clock","tb","mask","source_sha256"):
                z.pop(h)
        else:z=None
    else:
        z=sites(out,metric,name,item,arc,ids)
    b,sc,delta=chart(ctx,cfg,item)
    dims=dict(delta=delta,scale=b.mag,seed=b.c.rig,units=b.units,scene=lf.stamp(sc),source=sha,clock=c.pts)
    if z is None:
        return dict(**dims,base=np.empty(0))
    e,R,J=response(z,b,c,sc,delta,w["metres"])
    require(np.allclose(e,z["base"],rtol=0,atol=.0001),("initial UV mismatch",name,abs(e-z["base"]).max()))
    lf.store_matrix(z,"R",R)
    return dict(**z,**dims,jac=J)


def linearize(ctx,cfg,item,out,metric,arc,ids,path,*,native=False,extend=False):
    save_arrays(path,**derivative_values(ctx,cfg,item,out,metric,arc,ids,native=native,extend=extend))
    return digest(path)


def derivatives(ctx,cfg,job,out,workers,*,native=False,extend=False):
    require(not extend or native,"neighbours require native frames")
    origin="neighbours" if extend else "native"
    metric=ctx[-1]/cfg["metric"]
    root=out/("wider" if extend else "dense" if native else "responses")
    root.mkdir(exist_ok=True)
    key=root/"files.json"
    index=read(key) if key.exists() else {}
    arc=None if native else arrays(metric/"predictions.npz")
    scans=read(out/origin/"sources.json") if native else None
    planned=set()
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            if native:
                require(name in scans and scans[name]["sha"]==digest(out/origin/name),"changed dense input")
            path=root/name
            require(path.resolve().parent.parent==root,"derivative location")
            path.parent.mkdir(exist_ok=True)
            planned.add(name)
            if name in index:
                if native and not path.exists():
                    from .ptz_derivative_cache import restore
                    restore(path,index[name],lambda:derivative_values(
                        ctx,cfg,item,out,metric,None,None,native=True,extend=extend))
                require(digest(path)==index[name],"line derivatives changed")
            else:
                ids=None if native else np.flatnonzero((arc["pg"]==pg)&(arc["shot"]==k))
                pending[name]=pool.submit(linearize,ctx,cfg,item,out,metric,arc,ids,path,native=native,extend=extend)
        for name,task in pending.items():
            index[name]=task.result()
            save_json(key,index)
            if len(index)%10==0:print("projection derivatives",len(index),flush=True)
    require(set(index)==planned,"duplicate shots")
    return index

def changed_locations(z,f,after):
    """Move the same physical station on each regenerated path. Board corners stay at their surveyed heights."""
    names=np.unique(z["label"][z["kind"]<CORNER])
    keys={p["label"]:k for k,p in f.paths.items() if p["layer"]=="ice"}
    xyz=z["xyz"].copy()
    for h in names:
        key=keys[h]
        i=np.flatnonzero((z["label"]==h)&(z["kind"]<CORNER))
        p,q=[np.asarray(g.paths[key]["parameters"]) for g in (f,after)]
        if f.paths[key]["kind"]==0:
            axis=p[3:6]-p[:3]
            u=(xyz[i]-p[:3])@axis/(axis@axis)
            xyz[i]=q[:3]+u[:,None]*(q[3:6]-q[:3])
        else:
            xyz[i]=q[:3]+(xyz[i]-p[:3])*(q[3]/p[3])
    if getattr(after,"marking_plane",None) is not None:
        from .ptz_geometry import marking_surface
        i=z["kind"]<CORNER
        xyz[i]=marking_surface(xyz[i],after.marking_plane)
    return xyz


def check_sites(z,c,f,after,metres,step):
    from .ptz_geometry import on_ice

    if not len(z["base"]):
        return dict(error=np.empty(0),linear=np.empty(0),cm=np.empty(0))
    xyz=changed_locations(z,f,after)
    proj=c.project(f.core,z["frame"],xyz)
    require(not proj["status"].any(),"lost line or arc projection")
    error=np.sum((z["uv"]-proj["uv"])*z["n"],axis=1)
    linear=z.get("observed",z["base"])+lf.matrix(z,"R")@step if step is not None else error.copy()
    require(np.isfinite(error).all() and np.isfinite(linear).all(),"invalid check")
    # Radial displacement at the same original pixels, including the previous
    # opposite-side ambiguities. Never back-project remote lines to centimetres.
    cm=np.full(len(error),np.nan)
    idx=np.flatnonzero(z["kind"]==ARC)
    if len(idx):
        world,_=on_ice(f.core,c,z["frame"][idx],z["uv"][idx],plane=getattr(after,"marking_plane",None))
        path={v["label"]:np.asarray(v["parameters"][:4]) for v in after.paths.values() if v["kind"]==1}
        centre=np.array([path[h] for h in z["label"][idx]])
        cm[idx]=(np.linalg.norm(world-centre[:,:2],axis=1)-centre[:,3])*metres*100
        require(np.isfinite(cm[idx]).all(),"lost circle inverse")
    return dict(error=error,linear=linear,cm=cm,uv=proj["uv"])


def at_stations(f,c,a,s):
    """Independent single-pass replay after station profiling, including fixed points."""
    from .ptz_geometry import batches
    err=np.full(len(s),np.nan)
    for i in batches(a):
        key=f.keys[a["path"][i[0]]]
        xyz,deriv=f.at(key,s[i])
        q=c.project(f.core,a["frame"][i],xyz,jac=True)
        require(not q["status"].any(),"invalid frozen station")
        t=np.einsum("nij,nj->ni",q["jacobian_xyz"],deriv)
        n=t[:,::-1]*[-1.,1.]
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-15)
        diff=a["uv"][i]-q["uv"]
        err[i]=np.where(a["fixed"][i],np.linalg.norm(diff,axis=1),np.sum(diff*n,axis=1))
    return err


def movement(ctx,item,after,cam):
    from .ptz_pixels import model_samples
    from .ptz_replay import motion
    from .ptz_compare import motion as registered_motion
    from ..storage import AssetStore
    pg,k,m,primary,w,f,c,sha=item
    if primary:
        with np.load(ctx[-1]/pg/(k+"_replay_joint.npz")) as z:
            require(np.array_equal(z["ctrl"],c.ctrl) and np.array_equal(z["rig"],c.rig)
                    and str(z["solution"])==sha,"parent motion")
            reference=z["flow"]
            support=z["support"]
            old_drift=z["drift"]
        observed=motion(w,k,cam,after)
        result=dict(flow0=reference,flow=observed["flow_median"],count0=support,count=observed["flow_n"],
                    drift0=old_drift,drift=observed["slow_drift"])
    else:
        folder=AssetStore(Path.cwd()).data/"events"/w["event"]/ctx[3]["audit"]/pg/k
        require(digest(folder/"pixels.npz")==read(folder/"pixels.json")["hashes"]["pixels.npz"],"motion audit")
        with np.load(folder/"pixels.npz") as z:
            require(np.array_equal(z["pts"],c.pts) and np.array_equal(z["rig"],c.rig),"motion origin")
            shot=SimpleNamespace(flow=z["flow"],native=f.core)
        old,acc0=registered_motion(shot,c)
        new,acc1=registered_motion(shot,cam)
        count=np.bincount(shot.flow[:,0].astype(int),minlength=len(c.pts))[:-1]
        result=dict(flow0=old[:-1],flow=new[:-1],count0=count,count=count,acc0=acc0[:-1],acc=acc1[:-1])
    before,new=model_samples(c,f),model_samples(cam,after)
    require(not new["invalid"].any() and not before["invalid"].any() and
            np.array_equal(new["times"][:,0],cam.time) and np.array_equal(cam.pts,c.pts)
            and np.array_equal(new["times"][:-1,3],(cam.time[1:]+cam.time[:-1])*.5)
            and np.allclose(new["times"][:,1:3],cam.time[:,None]+cam.rig[37]*np.array([-.5,.5]),rtol=0,atol=1.e-12)
            and len(result["flow"])==len(c.pts)-1 and np.isfinite(new["midpoint_px"][:-1]).all(),
            "continuous replay failed")
    result.update(mid0=before["midpoint_px"][:-1],mid=new["midpoint_px"][:-1],
                  ptz=new["ptz"],fx=new["fx"],centre=new["centre"],times=new["times"])
    from ..session.ptz_curve_repair import intervals
    for ext,camera in (("0",c),("",cam)):
        for name,v in intervals(camera).items():result["curve_"+name+ext]=v
    return result


def physical(ctx,base,cfg,item,out,step,state,path,*,shared=False,identity=None,timing=None,profile=None):
    from .ptz_replay import spans
    from .ptz_report import csv_file

    pg,k,m,primary,w,f,c,sha=item
    p,sc,audit=lf.restore(base,cfg,item)
    b=p.b
    nv=len(p.controls)
    name=pg+"/"+k+".npz"
    z=arrays(out/"responses"/name)
    require(str(z["source"])==sha and np.array_equal(z["delta"],p.delta[:len(z["delta"])]) and
            not p.delta[len(z["delta"]):].any() and
            np.array_equal(z["clock"],c.pts) and np.array_equal(z["scale"],b.mag)
            and np.allclose(z["seed"],b.c.rig,rtol=0,atol=1.e-12),"stale camera chart")
    require(step.shape==(nv+len(p.delta),) and np.isfinite(step).all() and
            step[nv+pa.CAMERA.index("readout")]==0 and
            np.allclose(p.delta[pj.NC:]+step[nv+pj.NC:],state,rtol=0,atol=1.e-10),"invalid physical step")
    # Record both the original audited error and a symmetric branch search.
    # A changed profiling algorithm must not count as a camera improvement.
    if identity is not None:
        require(str(identity["source"])==sha and np.array_equal(identity["tb"],w["tb"]),"foreign material ledger")
        lf.apply_identity(b,c,identity)
    profiled=b.evaluate(p.controls,c.rig)[1]["err"]
    seed=c
    if shared or profile:
        head=arrays(lf.head_root(out,profile)/"heads"/name)
        seed=lf.anchor_installation(p,head,c,primary)
        z.update(different_camera(ctx,cfg,item,head,z))
        require(np.array_equal(z["scale"],b.mag) and np.array_equal(z["delta"],p.delta),"shared camera mismatch")
    delta=np.r_[p.delta[:pj.NC]+step[nv:nv+pj.NC],state]
    controls=p.controls+step[:nv]
    rig=ba.mount(b.c.rig,b.units*delta[:pj.NC])
    cam=b.camera(controls,rig)
    require(rig[37]==seed.rig[37] and abs(rig[37])<.019 and np.isfinite(cam.ctrl).all(),"changed readout")
    if primary:
        p.set_scene(delta)
        list(lf.fa.supplemental(p,cam,audit,derivative=False))
    else:
        b.f=p.scene.shifted(b,state)
    after=b.f
    require(np.array_equal(f.board,after.board),"board moved")
    cost,r=b.evaluate(controls,cam.rig)
    from .ptz_optics_limits import disk_margin,zoom_interval
    extra={}
    if timing is not None:
        from ..session import ptz_curve_repair as cp
        from .ptz_geometry import residuals

        rec=arrays(out/"background"/name)
        require(str(rec["source"])==w["source_sha256"] and str(rec["camera"])==sha and
                np.array_equal(rec["tb"],w["tb"]),"transition parent")
        b.normal=r["normal"]
        extra.update(raw_ctrl=cam.ctrl,raw_dt=cam.dt,raw_error=r["err"])
        opts=dict(timing)
        global_flow=opts.pop("continuous",None)
        repeats=np.zeros(len(cam.pts)-1,bool)
        if opts.pop("repeat_exposures",False):
            from .ptz_line_native import repeats as confirm_repeats
            repeats,values,proof=confirm_repeats(w,cam,rec)
            extra.update(parent_time=cam.time,repeats=repeats,repeat_evidence=values,repeat_luma=proof)
        cam,refit,coarse=cp.exposure_rows(cam,b,r["s"],rec,repeats,**opts)
        require(np.array_equal(cp.exposure_times(c.time,repeats),cam.time),"unexpected exposure clock")
        extra.update(refit)
        if global_flow is not None:
            motion=arrays(out/"continuous"/name)
            require(str(motion["source"])==w["source_sha256"] and str(motion["camera"])==sha and
                    str(motion["mask"])==str(rec["mask"]) and np.array_equal(motion["tb"],w["tb"]),
                    "changed continuous tracking")
            extra["local_ctrl"]=cam.ctrl
            global_flow=dict(global_flow)
            adaptive=global_flow.pop("adaptive",False)
            words=global_flow.pop("words",None)
            material=drift_materials(item,after,out,adaptive=adaptive,words=words,screen=cfg.get("screen")) if global_flow.get("landmarks") is not None else None
            cam,extra["drift"]=cp.drift(cam,coarse,after,motion,refit["held"]&~repeats,materials=material,**global_flow)
        r=residuals(after,b.a,cam,init=b.station,guard_print=b.w.get("closed",False),guard_ring=True)
        if primary:list(lf.fa.supplemental(p,cam,audit,derivative=False))
    zoom=zoom_interval(cam)
    margin,worst=disk_margin(cam.rig,zoom,steps=4096)
    require(margin>0.,("lost full image lens coverage",name,margin,worst))
    replay=at_stations(after,cam,b.a,r["s"])
    frozen=at_stations(after,cam,b.a,b.station)
    require(np.isfinite(cost) and np.allclose(replay,r["err"],rtol=0,atol=1.e-6),"station replay")
    actual=check_sites(z,cam,f,after,w["metres"],step)
    motion=movement(ctx,item,after,cam)
    desc=path.parent
    n=b.n_current
    case={h:t[:n] for h,t in b.a.items() if h in ("frame","path")}
    alerts=spans(k,after,cam,case,profiled[:n],replay[:n])
    csv_file(desc/(k+"_spans.csv"),alerts,["shot","flag","path","name","pid","first_pts","last_pts",
                                        "peak_pts","exposures","observations","before","after","worst"])
    pid=b.a["path"]
    labels=np.array([after.paths[h]["label"] for h in after.keys])
    layer=np.array([after.paths[h]["layer"] for h in after.keys])
    field_values=p.scene.values+p.scene.directions@state
    if getattr(after,"marking_plane",None) is not None:extra["marking_plane"]=after.marking_plane
    save_arrays(path,pts=c.pts,tb=w["tb"],source=w["source_sha256"],origin=sha,ctrl=cam.ctrl,rig=cam.rig,
                time=cam.time,first=cam.first,dt=cam.dt,x=controls,delta=delta,scene_values=field_values,
                station=r["s"],normal=r["normal"],err=replay,base=b.base_error,frame=b.a["frame"],
                frozen=frozen,profiled=profiled,
                weight=b.a["weight"],pid=pid,labels=labels,layers=layer,primary=n,objective=cost,
                fixed=b.a["fixed"],rejected=b.rejected,logzoom=zoom,margin=margin,minimum_at=worst,
                **audit,**extra)
    save_arrays(desc/(k+"_check.npz"),**actual,**motion)
    return {path.relative_to(path.parent.parent).as_posix():digest(path) for path in
            (path,desc/(k+"_check.npz"),desc/(k+"_spans.csv"))}


def replay(ctx,job,base,cfg,out,trial,workers,*,timing=None):
    dest=trial/"fit"
    dest.mkdir(exist_ok=True)
    steps=arrays(trial/"steps.npz")
    proposal=read(trial/"proposal.json")
    require(proposal.get("paint")==cfg.get("paint"),"different neighbouring geometry")
    cfg=dict(cfg,screen=proposal.get("options",{}).get("screen"))
    state=np.array(proposal["state"])
    key=trial/"replay.json"
    proof=proposal.get("proof",{})
    require(all((out/h).resolve().is_relative_to(out.resolve()) and digest(out/h)==s
                for h,s in proof.items()),"unbound solve inputs")
    shared=proposal.get("params",{}).get("share",False)
    ledger="material_conflicts" if "material_conflicts/files.json" in proof else "identity"
    identity=read(out/ledger/"files.json") if ledger+"/files.json" in proof else None
    profile=proposal.get("profile")
    root=lf.head_root(out,profile)
    first=root/"heads"/"files.json"
    require(not(shared or profile) or first.relative_to(out).as_posix() in proof,"missing shared head proof")
    head=read(first) if shared or profile else None
    ref=dict(schema="rinkspace.ptz-line-replay/4",proposal=digest(trial/"proposal.json"),
             steps=digest(trial/"steps.npz"),timing=timing)
    transitions=None
    continuous=None
    if timing is not None:
        transitions=read(out/"background"/"files.json")
        ref["motion"]=digest(out/"background"/"files.json")
        if timing.get("continuous") is not None:
            continuous=read(out/"continuous"/"files.json")
            ref["continuous"]=digest(out/"continuous"/"files.json")
            if timing["continuous"].get("landmarks") is not None:
                require(ledger=="material_conflicts" and identity is not None,"missing panel evidence")
                ref["landmarks"]=landmark_sources(out,steps,adaptive=timing["continuous"].get("adaptive",False),
                                                  words=timing["continuous"].get("words"))
    require(ref["steps"]==proposal["steps"] and proposal["normal"]==digest(out/"equations"/"normal.json")
            and proposal["controls"]==digest(out/"responses"/"files.json"),"unmatched physical proposal")
    index=read(key) if key.exists() else dict(**ref,files={})
    require(all(index[h]==v for h,v in ref.items()) and all(digest(dest/n)==s for n,s in index["files"].items()),
            "changed replay")
    pending={}
    seen=set()
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=dest/name
            require(name in steps and name not in seen and path.resolve().parent.parent==dest,"unexpected replay")
            seen.add(name)
            if head is not None:require(head[name]==digest(root/"heads"/name),"different transferred head")
            if transitions is not None:require(transitions[name]==digest(out/"background"/name),"transition changed")
            if continuous is not None:require(continuous[name]==digest(out/"continuous"/name),"tracking changed")
            if identity is not None:require(identity[name]==digest(out/ledger/name),"weight source changed")
            if name not in index["files"]:
                path.parent.mkdir(exist_ok=True)
                change=None
                if identity is not None:
                    with np.load(out/ledger/name) as data:
                        change={h:data[h] for h in data.files if not h.startswith("test_")}
                pending[name]=pool.submit(physical,ctx,base,cfg,item,out,steps[name],state,path,
                                          shared=shared,identity=change,timing=timing,profile=profile)
        for name,task in pending.items():
            index["files"].update(task.result())
            save_json(key,index)
            print("physical replay",len(index["files"])//3,name,flush=True)
    require(seen==set(steps) and len(index["files"])==len(seen)*3,"incomplete replay")
    rigs={}
    offsets={}
    exceptions=proposal["options"].get("individual",[])
    keep=[i for i,p in enumerate(pa.CAMERA) if p not in exceptions]
    sources=read(out/"scan"/"sources.json") if shared else None
    common=None
    for name in seen:
        with np.load(dest/name) as data:
            scene=np.r_[data["scene_values"],data.get("marking_plane",np.zeros(2))]
            if common is None:common=scene
            require(np.allclose(common,scene,atol=1.e-11,rtol=0),"field split in replay")
            if shared:
                mount=sources[name]["mount"]
                group=(mount,sources[name]["programme"]) if exceptions else mount
                require(np.array_equal(rigs.setdefault(group,data["rig"]),data["rig"]),"physical head split")
                delta=data["delta"][keep]
                require(np.array_equal(offsets.setdefault(mount,delta),delta),"common camera offsets split")
    return index


def installation_chart(ctx,cfg,item,head):
    c0=item[6]
    require(str(head["source"])==item[7] and np.array_equal(head["pts"],c0.pts),"wrong transferred trajectory")
    cam=replace(c0,ctrl=head["ctrl"],rig=head["rig"])
    b,sc,delta=chart(ctx,cfg,item)
    b.c=cam
    fx=np.exp(cam.ctrl[:,2])
    b.mag=np.c_[fx,fx,np.full(len(fx),800.)]
    delta[:pj.NC]=0.
    return b,sc,delta


def different_camera(ctx,cfg,item,head,z):
    b,sc,delta=installation_chart(ctx,cfg,item,head)
    changes={}
    if len(z["base"]):
        error,R,jac=response(z,b,b.c,sc,delta,item[4]["metres"])
        lf.store_matrix(changes,"R",R)
        changes.update(observed=error,jac=jac)
    return dict(**changes,scale=b.mag,delta=delta,seed=b.c.rig,clock=b.c.pts,source=item[7],scene=lf.stamp(sc))


def shared_derivatives(ctx,job,cfg,out,workers,*,profile=None,extend=False):
    root=lf.head_root(out,profile)
    origin=out/("neighbours" if extend else "native")
    folder=root/"shared"/("wider" if extend else "dense")
    folder.mkdir(exist_ok=True,parents=True)
    first=read(root/"heads"/"files.json")
    native=read(origin/"sources.json")
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    info=dict(schema="rinkspace.shared-controls/1",heads=digest(root/"heads"/"files.json"),
              native=digest(origin/"sources.json"))
    if (folder/"inputs.json").exists():require(read(folder/"inputs.json")==info,"changed shared controls")
    else:save_json(folder/"inputs.json",info)
    def values(item,name):
        z=arrays(origin/name)
        require(str(z["source"])==item[7] and np.array_equal(z["clock"],item[6].pts),"wrong probe chart")
        return different_camera(ctx,cfg,item,arrays(root/"heads"/name),z)
    def one(item,name,path):
        save_arrays(path,**values(item,name))
        return digest(path)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder and digest(root/"heads"/name)==first[name] and
                    digest(origin/name)==native[name]["sha"],"invalid shared camera input")
            if name in saved:
                if not path.exists():
                    from .ptz_derivative_cache import restore
                    restore(path,saved[name],lambda:values(item,name))
                require(digest(path)==saved[name],"changed response")
            else:
                path.parent.mkdir(exist_ok=True)
                pending[name]=pool.submit(one,item,name,path)
        for name,task in pending.items():
            saved[name]=task.result()
            save_json(key,saved)
            if len(saved)%10==0:print("shared response",len(saved),flush=True)
    require(set(saved)==set(first)==set(native),"missing shared response")
    return saved


def radial_jacobian(f,b,c,sc,delta,z,metres,*,height=False):
    """Differentiate signed radius *at the observed ray* via the inverse function theorem.

    A radial residual in cm cannot in general be obtained by dividing a
    reprojection error by a sensitivity at a neighbouring point of the arc.
    Roll, zoom and the picked row all enter the native projection derivative.
    """
    from .ptz_geometry import on_ice
    scale=100.*metres
    uv=z["uv"]
    frame=z["frame"]
    points,inv=on_ice(f.core,c,frame,uv)
    path={v["label"]:np.asarray(v["parameters"][:4]) for v in f.paths.values() if v["kind"]==1}
    table,ii=np.unique(z["label"],return_inverse=True)
    centre=np.asarray([path[h] for h in table])[ii]
    d=points-centre[:,:2]
    r=np.linalg.norm(d,axis=1)
    require((r>1.e-9).all() and np.isfinite(inv).all() and (centre[:,2]==0.).all(),"invalid inverse derivative")
    unit=d/r[:,None]
    e=scale*(r-centre[:,3])
    n=scale*np.einsum("ni,nij->nj",unit,inv)
    gain=1./np.linalg.norm(n,axis=1)
    xyz=np.c_[points,np.zeros(len(r))]
    def error(cam):
        p=cam.project(f.core,frame,xyz)
        require(not p["status"].any(),"invalid inverse camera derivative")
        return np.sum(n*(uv-p["uv"]),axis=1)
    check,J=ps.local_jacobian(b,c,delta[:pj.NC],frame,error)
    require(np.max(abs(check))<.001,"ice ray round trip")
    unit3=np.c_[unit,np.zeros(len(r))]
    contour=dict(label=z["label"],xyz=centre[:,:3]+centre[:,3,None]*unit3,kind=z["kind"])
    B=field_jacobian(contour,-scale*unit3,sc,delta[pj.NC:],f)
    yaw=np.arctan2(unit[:,1],unit[:,0])
    da=(np.degrees(yaw)-z["id"]*360./cv.ANGLES+180.)%360.-180.
    result=e,gain,da,sparse.hstack([J,B],format="csr")
    if height:
        p=c.project(f.core,frame,xyz,jac=True)
        dz=-np.sum(n*p["jacobian_xyz"][:,:,2],axis=1)
        G=dz[:,None]*np.c_[np.full(len(r),.01/metres),points[:,1]*(.01/15.)]
        require(not p["status"].any() and np.isfinite(G).all(),"height of bearing ray")
        return (*result,G)
    return result


def inverse_plane_columns(a,grid,f,c,basis,metres):
    """Differentiate exact observed-ray distances at the parent shot's measured pixels."""
    from .ptz_geometry import on_ice
    if not len(a["observed"]):return np.empty((0,2))
    i,x=np.unique(np.r_[a["left"],a["right"]],return_inverse=True)
    left,right=np.split(x,2)
    with np.load(grid) as z:
        fr,uv,labels=(z[h][i] for h in ("frame","uv","label"))
    require(np.all(c.pts[fr[left]]==a["pts"]) and np.all(fr[left]==fr[right]) and
            np.array_equal(labels[left],labels[right]) and not np.any(f.marking_plane),"wrong pair of rays")
    paths={v["label"]:np.asarray(v["parameters"][:4]) for v in f.paths.values() if v["kind"]==1}
    key,ix=np.unique(labels,return_inverse=True)
    ctr=np.array([paths[h] for h in key])[ix]
    xy,inv=on_ice(f.core,c,fr,uv)
    d=xy-ctr[:,:2]
    r=np.linalg.norm(d,axis=1)
    unit=d/r[:,None]
    proj=c.project(f.core,fr,np.c_[xy,np.zeros(len(xy))],jac=True)
    def combine(A):return A[left]+A[right]*(left!=right)[:,None]
    check=combine(100.*metres*(r-ctr[:,3])[:,None])[:,0]
    require(not proj["status"].any() and np.allclose(check,a["observed"],atol=1.e-6,rtol=0),
            "inverse height expansion mismatch")
    # Keep the source pixel fixed while the intersection moves along its ray.
    dz=-100.*metres*np.einsum("ni,nij,nj->n",unit,inv,proj["jacobian_xyz"][:,:,2])
    R=combine(dz[:,None]*np.c_[np.ones(len(xy)),xy[:,1]]*basis)
    require(np.isfinite(R).all(),"invalid inverse height response")
    return R


def diameter_rows(ctx,cfg,item,out,trial,step,state,path,head=None):
    from .ptz_line_report import installed,sector_pairs
    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
    if head is None:
        b,sc,delta=chart(ctx,cfg,item)
        original=c
    else:
        b,sc,delta=installation_chart(ctx,cfg,item,arrays(head))
        original=b.c
    require(cam.ctrl.shape==c.ctrl.shape and np.allclose(cam.ctrl,original.ctrl+step[:c.ctrl.size].reshape(-1,3)/b.mag,
            atol=1.e-10,rtol=0),"radial expansion requires original knots")
    delta+=step[c.ctrl.size:]
    require(np.allclose(ba.mount(b.c.rig,b.units*delta[:pj.NC]),cam.rig,atol=1.e-10,rtol=0),"radial expansion rig")
    tags=cfg["labels"]+cfg["control"][1:]
    grid=out/"native"/name
    with np.load(grid) as z:
        take=np.flatnonzero((z["kind"]==ARC)&(z["branch"]>1.25)) if len(z["base"]) else np.empty(0,int)
        if len(take):
            labels,ix=np.unique(z["label"][take],return_inverse=True)
            label=np.array([tags.index(h) for h in labels])[ix]
            frame,sector=z["frame"][take],z["id"][take]
            i,j=sector_pairs(frame,label,sector,label==0)
        else:i=np.empty(0,int)
        if len(i):
            select,inverse=np.unique(np.r_[i,j],return_inverse=True)
            u,v=np.split(inverse,2)
            data={k:z[k][take[select]] for k in ("uv","frame","label","id","kind")}
    base=dict(clock=c.pts,source=sha,native=digest(grid),origin=digest(trial/"fit"/name),tags=tags)
    if not len(i):
        save_arrays(path,**base,observed=np.empty(0))
        return digest(path)
    e,g,da,R=radial_jacobian(after,b,cam,sc,delta,data,w["metres"])
    single=i==j
    mtx=sparse.csr_matrix((np.r_[np.ones(len(i)),(~single).astype(float)],
                           (np.tile(np.arange(len(i)),2),np.r_[u,v])),shape=(len(i),len(e)))
    mtx.eliminate_zeros()
    J=mtx@R
    observed=mtx@e
    # A diameter is the sum of both radii, not their average.
    gain=1./np.sqrt(mtx@(1./g**2))
    require(np.isfinite(J.data).all() and (gain>0.).all() and np.isfinite(observed).all(),"invalid radial expansion")
    lf.store_matrix(base,"R",J)
    save_arrays(path,**base,observed=observed,e=observed-J@step,pts=c.pts[frame[i]],frame=frame[i],
                label=label[i],sector=sector[i],left=take[i],right=take[j],gain=gain,angle=np.c_[da[u],da[v]])
    return digest(path)


def ray_rows(ctx,cfg,item,out,trial,step,state,path,head=None):
    """Angular interpolation of existing independent readings at the parent pose."""
    from .ptz_line_report import installed,sector_pairs
    pg,k,_,_,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    cam,after=installed(ctx,cfg,item,trial/"fit"/name,state)
    if head is None:b,sc,delta=chart(ctx,cfg,item)
    else:b,sc,delta=installation_chart(ctx,cfg,item,arrays(head))
    delta+=step[c.ctrl.size:]
    require(cam.ctrl.shape==c.ctrl.shape and np.allclose(ba.mount(b.c.rig,b.units*delta[:pj.NC]),
            cam.rig,atol=1.e-10,rtol=0),"wrong bearing expansion")
    tags=cfg["labels"]+cfg["control"][1:]
    grid=out/"native"/name
    base=dict(clock=c.pts,source=sha,native=digest(grid),origin=digest(trial/"fit"/name),tags=tags)
    with np.load(grid) as z:
        take=np.flatnonzero((z["kind"]==ARC)&(z["branch"]>1.25)) if len(z["base"]) else np.empty(0,int)
        if not len(take):
            save_arrays(path,**base,observed=np.empty(0))
            return digest(path)
        data={k:z[k][take] for k in ("uv","frame","label","id","kind")}
    labels,ix=np.unique(data["label"],return_inverse=True)
    code=np.array([tags.index(h) for h in labels])[ix]
    t=data["frame"]
    e,g,da,R,z=radial_jacobian(after,b,cam,sc,delta,data,w["metres"],height=True)
    a,d,alpha,sector=cv.bearing_samples(t,code,data["id"],da)
    u,v=sector_pairs(t[a],code[a],sector,code[a]==0)
    if not len(u):
        save_arrays(path,**base,observed=np.empty(0))
        return digest(path)
    # Each sample is an interpolation, with both end points fixed for the solve.
    left=np.c_[a[u],d[u]]
    right=np.c_[a[v],d[v]]
    single=u==v
    w1=np.c_[1.-alpha[u],alpha[u]]
    w2=np.c_[1.-alpha[v],alpha[v]]*(~single)[:,None]
    indices=np.c_[left,right]
    coef=np.c_[w1,w2]
    # CSR compaction is in-place. Never let it rewrite the source address book.
    A=sparse.csr_matrix((coef.ravel(),indices.ravel(),4*np.arange(len(u)+1)),shape=(len(u),len(t)),copy=True)
    A.eliminate_zeros()
    J=A@R
    observed=A@e
    require(np.allclose(coef.sum(1),np.where(single,1.,2.),atol=1.e-12,rtol=0.)
            and np.allclose((coef*e[indices]).sum(1),observed,atol=1.e-9,rtol=0.)
            and np.all(t[indices]==t[a[u],None]) and np.all(code[indices]==code[a[u],None]),
            "unreproducible physical bearing")
    # Adjacent samples in a single smoothed strip are correlated. Give no
    # information bonus to a pair whose two interpolation weights are equal.
    gain=1./np.hypot((w1/g[left]).sum(1),(w2/g[right]).sum(1))
    require(np.isfinite(J.data).all() and (gain>0.).all() and np.isfinite(observed).all(),"invalid angular expansion")
    lf.store_matrix(base,"R",J)
    lt=take[left[:,0]]
    rt=np.where(single,lt,take[right[:,0]])
    save_arrays(path,**base,observed=observed,e=observed-J@step,pts=c.pts[t[a[u]]],frame=t[a[u]],
                label=code[a[u]],sector=sector[u],left=lt,right=rt,gain=gain,angle=da[indices],
                height=A@z,indices=take[indices],coefficients=coef)
    return digest(path)


def diameters(ctx,job,cfg,out,trial,workers,*,bearings=False):
    dest=trial/("ray_pairs" if bearings else "diameters")
    dest.mkdir(exist_ok=True)
    file=dest/"files.json"
    index=read(file) if file.exists() else {}
    proposal=read(trial/"proposal.json")
    state=np.array(proposal["state"])
    replay=read(trial/"replay.json")
    captures=read(out/"native"/"sources.json")
    require(replay["steps"]==proposal["steps"]==digest(trial/"steps.npz") and
            digest(trial/"proposal.json")==replay["proposal"] and replay.get("timing") is None,
            "invalid radial parent")
    profile=proposal.get("profile")
    heads=None
    if profile or proposal["params"].get("share",False):
        source=lf.head_root(out,profile)/"heads"
        heads=read(source/"files.json")
        require(digest(source/"files.json")==proposal["proof"][source.relative_to(out).as_posix()+"/files.json"],
                "radial camera source changed")
    steps=arrays(trial/"steps.npz")
    bind=dict(schema="rinkspace.radial-derivative/1",native=digest(out/"native"/"sources.json"),
              replay=digest(trial/"replay.json"))
    if bearings:bind.update(brackets="adjacent",limit=8.)
    if (dest/"inputs.json").exists():require(read(dest/"inputs.json")==bind,"radii changed")
    else:save_json(dest/"inputs.json",bind)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=dest/name
            require(path.resolve().parent.parent==dest and digest(trial/"fit"/name)==replay["files"][name] and
                    captures[name]["sha"]==digest(out/"native"/name),"changed radial input")
            path.parent.mkdir(exist_ok=True)
            head=None
            if heads is not None:
                head=source/name
                require(digest(head)==heads[name],"radial chart changed")
            if name in index:require(digest(path)==index[name],"changed radial response")
            else:pending[name]=pool.submit(ray_rows if bearings else diameter_rows,ctx,cfg,item,out,trial,steps[name],state,path,head)
        for name,t in pending.items():
            index[name]=t.result()
            save_json(file,index)
            if len(index)%20==0:print("inverse derivatives",len(index),flush=True)
    require(set(index)==set(steps),"partial radial derivatives")
    return index


def stroke_rows(item,z):
    from .ptz_balance import STATIONS
    from ..session.ptz_balance import edge_rows
    pg,k,m,primary,w,f,c,sha=item
    require(str(z["source"])==w["source_sha256"] and str(z["camera"])==sha
            and np.array_equal(z["tb"],w["tb"]) and np.array_equal(z["clock"],c.pts),"foreign vertical")
    a=edge_rows(z,1.)
    if a is None:return None
    frame,code,s=a["frame"],a["path"],a["station"]
    xyz=lf.station_locations(f,code,s)
    uv=a["uv"]
    # Compare horizontal intercepts at the very same measured image rows.
    t=np.flatnonzero(z["accepted"]).repeat(5)
    j=np.searchsorted(STATIONS,s)
    xy=z["uv"][t,j]
    h=np.gradient(z["uv"][np.flatnonzero(z["accepted"])],axis=1)
    dx,dy=h[np.arange(len(t))//5,j].T
    norm=np.column_stack([np.ones(len(code)),-dx/dy])
    base=uv[:,0]-xy[:,0]
    require(np.isfinite(norm).all() and np.allclose(base,z["centre"][t,j],rtol=0,atol=1.e-6)
            and np.array_equal(frame,z["frame"][t]) and np.array_equal(code,z["path"][t]),
            "vertical addresses changed")
    return dict(frame=frame,uv=uv,xyz=xyz,n=norm,kind=np.full(len(code),CORNER),
                label=code,base=base,mass=a["weight"]**2)


def panel_probes(item,out,name,v):
    """Use clear original-column transitions with capped mass per frame and physical edge."""
    pg,k,m,primary,w,f,c,sha=item
    src=out/"panel_rows"/name
    require(digest(src)==str(v["plate"]),"changed plate capture")
    with np.load(src) as z:a={h:z[h] for h in z if h!="raw"}
    require(str(a["camera"])==sha and np.array_equal(c.pts,a["clock"]) and
            np.array_equal(a["index"][a["take"]],v["panel_index"]),"other panel frame")
    ok=v["panel_clear"]
    if not ok.any():return None
    i=a["take"][ok]
    values=v["panel_data"][ok]
    frame=a["frame"][i]
    code=a["path"][i]
    ink=a["kind"][i]==2
    uv=a["uv"][i].copy()
    uv[:,1]=a["y"][i]+np.where(ink,values[:,0],values[:,1])
    norm=np.column_stack([-a["edge"][i],np.ones(len(i))])
    xyz=lf.station_locations(f,code,a["station"][i])
    base=uv[:,1]-a["ad"][i]
    check=c.project(f.core,frame,xyz)
    require(not check["status"].any() and np.allclose(
            np.sum((uv-check["uv"])*norm,axis=1),base,atol=.0002,rtol=0),"panel support mismatch")
    group=frame.astype(np.int64)*len(f.paths)+code
    _,group,count=np.unique(group,return_inverse=True,return_counts=True)
    mass=1./np.maximum(10.,count[group])
    return dict(frame=frame,uv=uv,xyz=xyz,n=norm,kind=np.full(len(code),CORNER),
                label=code,base=base,mass=mass,ink=ink)


def landmark_sources(out,names,*,adaptive=False,words=None):
    """Verify the exact image and derivative packets used by the motion adjustment."""
    manifests={}
    for folder in ("native","neighbours","uprights","colour","colour_edges","panel_rows","material_conflicts")+(("blur_edges",) if adaptive else ()):
        label="sources.json" if folder in ("native","neighbours") else "files.json"
        manifest=out/folder/label
        data=read(manifest)
        require(set(data)==set(names),"incomplete motion support")
        manifests[folder+"/"+label]=digest(manifest)
        for n,v in data.items():
            path=out/folder/n
            require(path.resolve().parent.parent==out/folder and digest(path)==(v["sha"] if isinstance(v,dict)else v),
                    "changed temporal landmarks")
    check=read(out/"colour_edges"/"inputs.json")
    require(check["raw"]==manifests["colour/files.json"] and check["legacy"]==manifests["uprights/files.json"],
            "unmatched colour evidence")
    if adaptive:
        bind=read(out/"blur_edges"/"inputs.json")
        require(bind["legacy"]==manifests["colour_edges/files.json"] and bind["raw"]==check["raw"],
                "other transition levels")
    if words:
        from . import ptz_print_audit as ta
        (proof,flow,local),bind=ta.local_source(out)
        require(words in ("pairs","absolute") and set(local)==set(flow)==set(names),"missing word stream")
        for folder,files in zip(("letters","letters/detail","letters/exposure","letters/local"),(*proof,local)):
            require(set(files)==set(names) and all(digest(out/folder/n)==files[n] for n in names),
                    "changed word measurements")
        manifests.update(bind)
    return manifests


def colour_rows(item,out,*,adaptive=False):
    """Use the dual-channel reading if available and the wider luma profile elsewhere."""
    name=item[0]+"/"+item[1]+".npz"
    col=arrays(out/"colour_edges"/name)
    common=col["accepted"]|col["ends"]
    if adaptive:
        phase=arrays(out/"blur_edges"/name)
        require(str(phase["readings"])==digest(out/"colour_edges"/name) and
                np.array_equal(common,phase["accepted"]),"changed physical border")
        if common.any():col["centre"]=phase["adaptive"]
    count=len(item[5].keys)
    selected=col["frame"][common]*count+col["path"][common]
    with np.load(out/"uprights"/name) as u:
        wide={h:u[h] for h in u.files if h not in ("raw","mid","contrast","width")}
    use=wide["accepted"]&~np.isin(wide["frame"]*count+wide["path"],selected)
    for group,source,accepted in (("print",col,col["accepted"]),("ends",col,col["ends"]),("tall",wide,use)):
        v=stroke_rows(item,dict(source,accepted=accepted))
        if v is not None:yield group,v


def drift_materials(item,after,out,*,adaptive=False,words=None,screen=None):
    """Physical addresses of absolute controls for the same-pair flow solve.

    A border gets one vote, with the colour estimate where available and
    the full-width luminance estimate elsewhere. Both remain in the audit.
    The only extra rows from old material addresses are clear, independently
    observed print and yellow transitions.
    """
    pg,k,m,primary,w,f,c,sha=item
    name=pg+"/"+k+".npz"
    yield from colour_rows(item,out,adaptive=adaptive)
    if words:
        from . import ptz_print_audit as ta
        source,_=ta.local_source(out)
        yield from ta.motion_landmarks(item,out,source,absolute=words=="absolute")
    mask=out/"material_conflicts"/name
    with np.load(mask) as p:
        v=panel_probes(item,out,name,{h:p[h] for h in ("plate","panel_index","panel_clear","panel_data")})
    if v is not None:
        for group,i in (("lower",v["ink"]),("foot",~v["ink"])):
            if i.any():yield group,{h:x[i]for h,x in v.items()}
    for source in ("native","neighbours"):
        with np.load(out/source/name) as z:
            require(np.array_equal(z["clock"],c.pts) and str(z["source"])==sha and
                    np.array_equal(z["tb"],w["tb"]),"wrong temporal landmarks")
            if not len(z["base"]):continue
            typ=z["kind"]
            blocked=overlay_pixels(z,screen)[1]
            arc=(typ==ARC)&(z["branch"]>1.25)
            for group,use in (("corner",typ==CORNER),("yellow",typ==BOARD),(source,(typ==LINE)|arc)):
                use &= ~blocked
                if not use.any():continue
                v={h:z[h][use] for h in ("label","frame","uv","base","n","xyz","kind")}
                v["xyz"]=changed_locations(v,f,after)
                if group=="corner":v["mass"]=np.full(len(v["frame"]),.5)
                else:
                    ix=np.unique(v["label"],return_inverse=True)[1]
                    address=ix*len(c.pts)+v["frame"]
                    _,index,count=np.unique(address,return_inverse=True,return_counts=True)
                    v["mass"]=1./np.maximum(count[index],6)
                yield group,v


def stroke_derivatives(ctx,job,cfg,out,workers,*,shared=False,profile=None,panels=False,adaptive=False,rails=False,bands=False,words=False):
    parent=lf.head_root(out,profile)
    rebase=bool(shared or profile)
    require(sum((panels,adaptive,rails,words))<=1,"ambiguous edge request")
    target="rail_response" if rails else "panel_response" if panels else "blur_response" if adaptive else "upright_response"
    if bands:
        require(rails,"band correction needs paired rail measurements")
        target="rail_band_response"
    if words:target="word_response"
    folder=(parent/"shared" if rebase else parent)/target
    folder.mkdir(exist_ok=True)
    src=out/("rails" if rails else "material_conflicts" if panels else "blur_edges" if adaptive else "uprights")
    if words:src=out/"letters"
    data=read(src/"files.json")
    index=read(out/"scan"/"sources.json")
    key=folder/"files.json"
    saved=read(key) if key.exists() else {}
    info=dict(schema="rinkspace.upright-response/1",source=digest(src/"files.json"),
              scan=digest(out/"scan"/"sources.json"))
    if words:
        from . import ptz_print_audit as ta
        proof,bind=ta.reading_source(out)
        info.update(schema="rinkspace.word-response/1",measurements=bind)
    if adaptive:
        info.update(schema="rinkspace.blur-response/1",colour=digest(out/"colour_edges"/"files.json"),
                    luma=digest(out/"uprights"/"files.json"))
    if panels:
        info.update(schema="rinkspace.panel-response/1",pictures=digest(out/"panel_rows"/"files.json"))
    if rails:
        from . import ptz_rail_profiles as rail
        model=rail.height_map(ctx,job,out,workers)
        info.update(schema="rinkspace.rail-response/1",model=digest(out/"rail_model"/"inputs.json"))
        scale=rail.band_scales(out) if bands else None
        if bands:info["band_scales"]=scale.tolist()
    if rebase:
        heads=read(parent/"heads"/"files.json")
        info["heads"]=digest(parent/"heads"/"files.json")
    if (folder/"inputs.json").exists():require(read(folder/"inputs.json")==info,"vertical origin changed")
    else:save_json(folder/"inputs.json",info)
    def one(item,name,path):
        if panels:probe=panel_probes(item,out,name,arrays(src/name))
        elif rails:probe=rail.probes(item,arrays(src/name),model,scale)
        elif words:probe=ta.spatial_words(item,out,proof,CORNER)
        elif adaptive:
            pieces=[]
            for group,v in colour_rows(item,out,adaptive=True):
                if group=="ends":v["mass"]*=.55
                pieces.append(v)
            probe={h:np.concatenate([x[h]for x in pieces]) for h in pieces[0]} if pieces else None
        else:
            with np.load(src/name) as z:
                probe=stroke_rows(item,{h:z[h] for h in z if h not in ("raw","mid","contrast","width")})
        if rebase:
            head=arrays(parent/"heads"/name)
            b,sc,delta=installation_chart(ctx,cfg,item,head)
            camera=b.c
        else:
            b,sc,delta=chart(ctx,cfg,item)
            camera=item[6]
        values=dict(clock=camera.pts,source=item[7],scene=lf.stamp(sc),delta=delta,units=b.units,
                    observed=np.empty(0),native=data[name])
        if probe is not None:
            e,R,_=response(probe,b,camera,sc,delta,item[4]["metres"])
            if not rebase:require(np.allclose(e,probe["base"],atol=1.e-5,rtol=0),"vertical origin")
            values.update(observed=e,reference=probe["base"],mass=probe["mass"])
            if panels or rails:values["ink"]=probe["ink"]
            if words:
                D,mass=ta.word_separation(probe)
                kind=np.where(probe["ink"],0,1)
                values.update(observed=np.r_[e,D@e],reference=np.r_[probe["base"],D@probe["base"]],
                              mass=np.r_[probe["mass"],mass],axis=np.r_[kind,np.full(len(mass),2)],
                              index=probe["index"])
                R=sparse.vstack([R,D@R],format="csr")
            lf.store_matrix(values,"R",R)
        save_arrays(path,**values)
        return digest(path)
    pending={}
    with ThreadPoolExecutor(workers) as pool:
        for item in cv.items(ctx,job):
            pg,k=item[:2]
            name=pg+"/"+k+".npz"
            path=folder/name
            require(path.resolve().parent.parent==folder and digest(src/name)==data[name]
                    and index[name]["camera"]==item[7],"changed vertical evidence")
            if rebase:require(digest(parent/"heads"/name)==heads[name],"different upright head")
            path.parent.mkdir(exist_ok=True)
            if name in saved:require(digest(path)==saved[name],"changed upright response")
            else:pending[name]=pool.submit(one,item,name,path)
        for name,t in pending.items():
            saved[name]=t.result()
            save_json(key,saved)
    require(set(saved)==set(data),"incomplete upright derivatives")
    return saved
