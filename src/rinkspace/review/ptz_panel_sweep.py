"""Cross the native paint samples by image column and by physical station."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from . import ptz_material_audit as material
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from .ptz_audit import save_json
from .ptz_report import csv_file
from ..session import ptz_panel_height as height

base = height.base


def visible(g, c, pid):
    """Conservative prescreen only. Native transects perform the actual clipping and slope tests."""
    world = g.exact(g.keys[pid],np.linspace(0.,1.,257))
    take = []
    for j in np.array_split(np.arange(len(c.pts)),1+len(c.pts)//256):
        p = c.project(g.core,np.repeat(j,len(world)),np.tile(world,(len(j),1)))
        uv = p["uv"].reshape(len(j),-1,2)
        inside = (p["status"].reshape(len(j),-1)==0)&(uv[:,:,0]>-130.)&(uv[:,:,0]<2050.)
        inside &= (uv[:,:,1]>-35.)&(uv[:,:,1]<1130.)
        dx,dy = np.diff(uv,axis=1).transpose(2,0,1)
        take.extend(j[(inside[:,:-1]&inside[:,1:]&(abs(dy)<.38*abs(dx))).any(1)])
    return np.asarray(take,dtype=int)


def survey(v, out, ref, stamp):
    path = out/"scans"/(v.name+".npz")
    key = dict(stamp=stamp,source=v.w["source_sha256"],camera=v.camera_sha,field=v.w["field"])
    if not path.exists():
        g,c,_,_ = base.panel.setup(v,out)
        ids = [i for i,p in enumerate(g.paths.values()) if p["label"]==ref["label"]]
        require(len(ids)==1, ("ambiguous stripe",v.name))
        pid = ids[0]
        if v.name==ref["shot"]:
            proof = arrays(out.parent/"panel_height"/"stripe.npz")
            raw = proof["scans"]
            use = proof["valid"]
            selected = np.arange(len(c.pts))
            require(np.array_equal(proof["pts"],c.pts[raw[:,0].astype(int)]) and
                    (raw[:,1]==pid).all(), "different focus stripe")
        else:
            selected = visible(g,c,pid)
            raw = material.broad(v,g,c,{int(j):{pid} for j in selected})
            use = np.zeros(len(raw),bool)
            for start in range(0,len(selected),80):
                subset = np.isin(raw[:,0],selected[start:start+80])
                use[subset] = base.image.stripe_support(raw[subset])
        # Keep the original positions, confidence and failed detections without caching images.
        base.house.save(path,**key,raw=raw,valid=use,selected=selected,pts=c.pts[selected])
    data = arrays(path)
    require(all(str(data[k])==x for k,x in key.items()),("changed stripe evidence",v.name))
    return path,dict(name=v.name,pg=v.pg,mount=v.mount,decoded=len(data["pts"]),probes=len(data["raw"]),
                     valid=int(data["valid"].sum()),frames=len(np.unique(data["raw"][data["valid"],0])))


def collect(views,out,ref,workers):
    stamp = base.motion.local.source_key(visible,survey,material.broad,material.stripe_columns,
                                         base.image.stripe_support,material.local.native)
    dest = out/"scans"
    require(dest.resolve()==dest,"unsafe stripe folder")
    dest.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(lambda v:survey(v,out,ref,stamp),views))
    paths,table = zip(*result)
    csv_file(out/"availability.csv",table)
    print("stripe survey",sum(r["decoded"] for r in table),sum(r["valid"] for r in table),
          sum(r["frames"] for r in table),flush=True)
    return list(paths)+[out/"availability.csv"]


def evaluate(g,cam,key,j,x,u,metres,delta=None):
    """Invert x after the implicit row projection. A trial stripe can move both in-plane and vertically."""
    s = u.copy()
    for _ in range(6):
        xyz,tangent = g.at(key,s)
        if delta is not None:
            dxyz,ds = delta(s)
            xyz = xyz+dxyz/(metres*1000.)
            tangent = tangent+ds/(metres*1000.)
        p = cam.project(g.core,j,xyz,jac=True)
        direction = np.einsum("nij,nj->ni",p["jacobian_xyz"],tangent)
        good = (p["status"]==0)&(abs(direction[:,0])>10.)
        du = x-p["uv"][:,0]
        if np.max(abs(du[good]),initial=0.) < 1.e-6:
            break
        s += np.clip(np.divide(du,direction[:,0],out=np.zeros(len(j)),where=good),-.02,.02)
    good &= (abs(du)<.0001)&(s>=0.)&(s<=1.)
    slope = np.divide(direction[:,1],direction[:,0],out=np.zeros(len(j)),where=good)
    normal = np.c_[-slope,np.ones(len(j))]
    world = np.einsum("ni,nij->nj",normal,p["jacobian_xyz"])
    return NS(s=s,xyz=xyz,x=x,y=p["uv"][:,1],normal=normal,world=world,good=good)


def surface_axes(g,key):
    ends = g.exact(key,np.array([0.,1.]))
    normal = np.cross(np.array([0.,0.,1.]),ends[1]-ends[0])
    return np.stack([normal/np.linalg.norm(normal),np.array([0.,0.,1.])])


def cameras(v,c,out):
    path = out.parent/"panel_height"/"solution"/"surveyed"/(v.name+".npz")
    return height.source.restore(path,NS(c=c,v=v)) if path.exists() else c


def readings(v,out):
    z = arrays(out/"scans"/(v.name+".npz"))
    a = z["raw"][z["valid"]]
    if not len(a):
        return None
    g,c,_,_ = base.panel.setup(v,out)
    require(np.array_equal(z["pts"],c.pts[z["selected"]]), "unpaired sweep clock")
    cam = cameras(v,c,out)
    m = v.w["metres"]
    j = a[:,0].astype(int)
    key = g.keys[int(a[0,1])]
    q = evaluate(g,cam,key,j,a[:,3],a[:,2],m)
    require(q.good.all(),("lost stripe station",v.name,int((~q.good).sum())))
    t = cam.time[j]+cam.rig[37]*(q.y/1079.-.5)
    pose = cam.pose(g.core,t)
    require(not pose["status"].any(),"invalid stripe row times")
    arm = q.xyz-pose["centre"]
    roll = .001*np.sum(q.world*np.cross(pose["rotation"][:,2],arm),axis=1)
    chart = surface_axes(g,key)
    shift = q.world@chart.T/(1000.*m)
    p = cam.pose(g.core,cam.time)
    speed = [np.gradient(p[k],cam.time) for k in ("pan","tilt","log_f")]
    # Derivatives include re-solving the source row and the same observed column.
    B = base.house.basis(cam,v.settings["step_seconds"])
    _,_,D = base.response(g,cam,j,q.xyz,q.normal,m,B)
    return NS(v=v,g=g,c=c,cam=cam,m=m,key=key,chart=chart,raw=a,j=j,x=q.x,y=a[:,5],u=q.s,
              error=a[:,5]-q.y,working=a[:,5]-a[:,4],shift=shift,roll=roll,lens=D,
              p=p,speed=np.stack(speed,axis=1),slope=-q.normal[:,0])


def transfer(g,cam,j,k,uv,far=False):
    """Re-intersect each observed ray. Its range is a sensitivity assumption."""
    from ..session.ptz_resection import navigation_xyz
    t = cam.time[j]+cam.rig[37]*(uv[:,1]/1079.-.5)
    p = cam.pose(g.core,t)
    world,kind = navigation_xyz(g.board,p,uv,free_ray=np.ones(len(j),bool) if far else False,classify=True)
    a = cam.project(g.core,j,world)
    b = cam.project(g.core,k,world)
    ok = (p["status"]==0)&(a["status"]==0)&(b["status"]==0)
    ok &= np.linalg.norm(a["uv"]-uv,axis=1)<.01
    return b["uv"],ok,kind


def background(g,c,j,k,frame,next_frame):
    """Two LK initialisations and a reverse pass on masked native pixels, without using any B1 points."""
    im,boxes = frame
    other,hide = next_frame
    if boxes is None or hide is None:
        return np.empty((0,10))
    mask = np.zeros_like(im)
    mask[24:1056,24:1896] = 255
    for l,t,r,b in boxes:
        cv2.rectangle(mask,(int(l)-22,int(t)-22),(int(r)+22,int(b)+22),0,-1)
    points = cv2.goodFeaturesToTrack(im,450,.0008,19,mask=mask,blockSize=7)
    if points is None:
        return np.empty((0,10))
    xy = points[:,0]
    pred,ok,kind = transfer(g,c,np.full(len(xy),j),np.full(len(xy),k),xy)
    ok &= ((pred>26.)&(pred<[1893.,1053.])).all(1)&(kind!=2)
    # Only above-ice texture. Never infer a marker behind the boards.
    pose = c.pose(g.core,c.time[j]+c.rig[37]*(xy[:,1]/1079.-.5))
    from ..session.ptz_resection import navigation_xyz
    xyz = navigation_xyz(g.board,pose,xy)
    ok &= (xyz[:,2]>.035*g.board[5])
    xy,seed = xy[ok].copy(),pred[ok].astype(np.float32)
    if not len(xy):
        return np.empty((0,10))
    options = dict(winSize=(29,29),maxLevel=2,criteria=(3,35,.004),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    delta = np.array([2.75,-2.5],np.float32)
    a,l,e = cv2.calcOpticalFlowPyrLK(im,other,xy,seed-delta,**options)
    b,r,f = cv2.calcOpticalFlowPyrLK(im,other,xy,seed+delta,**options)
    q = (a+b)*.5
    back,rev,err = cv2.calcOpticalFlowPyrLK(other,im,q,xy.copy(),**options)
    fb = np.linalg.norm(back-xy,axis=1)
    repeat = np.linalg.norm(a-b,axis=1)
    keep = (l&r&rev).ravel().astype(bool)&(fb<.55)&(repeat<.18)
    keep &= np.maximum(np.maximum(e,f),err).ravel()<14.
    keep &= ((q>20.)&(q<[1899.,1059.])).all(1)&~material.edges.footprint(q,np.array([20.,20.]),hide)
    return np.c_[np.full(len(xy),j),np.full(len(xy),k),xy,q,kind[ok],fb,repeat,keep]


def track(v,out,windows,cfg):
    g,c,_,_ = base.panel.setup(v,out)
    lengths = cfg["intervals"]
    signature = base.motion.local.source_key(transfer,background,track)
    key = dict(projection=signature,source=v.w["source_sha256"],camera=v.camera_sha,
               lengths=lengths,step=cfg["stride"],windows=windows)
    dest = out/"texture"/(v.name+".npz")
    if not dest.exists():
        pairs = {(j,j+n) for begin,end in windows for n in lengths
                 for j in range(begin,end-n,cfg["stride"])}
        require(pairs,"no motion probes")
        use = sorted({j for pair in pairs for j in pair})
        cache,parts = {},[]
        seen = []
        for k,im,boxes in material.local.native(v,c,use):
            seen.append(k)
            cache[k] = (im.copy(),boxes)
            for n in lengths:
                if (k-n,k) in pairs:
                    parts.append(background(g,c,k-n,k,cache[k-n],cache[k]))
            for j in list(cache):
                if j<=k-max(lengths):
                    del cache[j]
        require(seen==use,"lost native pair")
        t = np.vstack(parts)
        base.house.save(dest,**key,measure=t,pts=c.pts[t[:,:2].astype(int)])
    data = arrays(dest)
    require(all(np.array_equal(data[k],x) for k,x in key.items()) and
            np.array_equal(data["pts"],c.pts[data["measure"][:,:2].astype(int)]),"changed tracks")
    return dest


SLOTS = np.array([35,36,31,32,37])
SCALES = np.array([.02,.02,1.,1.,.005])
PARAMS = ("p1","p2","k1","k1_zoom","readout_s")


def altered(cam,delta):
    from dataclasses import replace
    r = cam.rig.copy()
    r[SLOTS] += delta
    return replace(cam,rig=r)


def design(g,cam,tracks,far=False):
    j,k = tracks[:,:2].astype(int).T
    point,valid,_ = transfer(g,cam,j,k,tracks[:,2:4],far)
    shifts = []
    for row in np.eye(len(SLOTS))*SCALES*.005:
        test,ok,_ = transfer(g,altered(cam,row),j,k,tracks[:,2:4],far)
        valid &= ok
        shifts.append((test-point)/.005)
    return point,tracks[:,4:6]-point,np.stack(shifts,axis=2),valid


def pair_design(t,uv,twist=False):
    """Schur nuisance for the two translations and isotropic zoom of each image pair."""
    labels,ix,count = np.unique(t[:,:2].astype(int),axis=0,return_inverse=True,return_counts=True)
    ix = ix.ravel()
    a = np.broadcast_to(np.eye(2),(len(t),2,2))
    d = (uv-[959.5,539.5])*.001
    controls = [a,d[:,:,None]]
    if twist:
        controls.append((d[:,::-1]*[-1.,1.])[:,:,None])
    return NS(a=np.concatenate(controls,axis=2),ix=ix,count=count,pairs=labels)


def remove_pairs(B,values,weight):
    """Independently remove similarity terms, never mix nonadjacent pairs or cuts."""
    w = B.a*weight[:,None,None]
    m = np.zeros((len(B.count),B.a.shape[-1],B.a.shape[-1]))
    b = np.zeros((len(B.count),B.a.shape[-1],values.shape[-1]))
    np.add.at(m,B.ix,w.transpose(0,2,1)@B.a)
    np.add.at(b,B.ix,w.transpose(0,2,1)@values)
    fit = np.linalg.solve(m,b)
    return values-B.a@fit[B.ix]


def estimate(t,p,e,d,indices,twist=False):
    """Fit a differential optical response with equal leverage for dense image pairs."""
    B = pair_design(t,p,twist)
    unit = np.minimum(1.,24./B.count[B.ix])
    w = unit
    values = np.concatenate([e[:,:,None],d[:,:,indices]],axis=2)
    beta = np.zeros(d.shape[2])
    for _ in range(7):
        z = remove_pairs(B,values,w)
        a,y = z[:,:,1:],z[:,:,0]
        mat = a.reshape(-1,len(indices))
        at = mat.T*np.repeat(w,2)
        x = np.linalg.solve(at@mat+np.eye(len(indices)),at@y.ravel())
        residual = y-a@x
        w = unit/np.hypot(1.,np.linalg.norm(residual,axis=1)/.6)
    beta[indices] = x
    return beta*SCALES


def selected_pairs(t,valid):
    _,ix,count = np.unique(t[:,:2],axis=0,return_inverse=True,return_counts=True)
    ix = ix.ravel()
    x = t[:,2]
    lo = np.full(len(count),np.inf)
    hi = -lo
    np.minimum.at(lo,ix[valid],x[valid])
    np.maximum.at(hi,ix[valid],x[valid])
    n = np.bincount(ix[valid],minlength=len(count))
    return valid & (n[ix]>=12)&((hi-lo)[ix]>=450.)


def texture(g,cam,path,far=False):
    z = arrays(path)
    a = z["measure"]
    require(np.array_equal(cam.pts[a[:,:2].astype(int)],z["pts"]), "lost native correspondence")
    # The support intersection must be on the board, with the background above used separately.
    t = a[(a[:,-1]==1)&(a[:,6]==0)]
    p,e,d,ok = design(g,cam,t,far)
    use = selected_pairs(t,ok)
    require(use.any(),"no broad material motion")
    return t[use],p[use],e[use],d[use]


def affine_residual(B,e):
    w = np.ones(len(e))
    for _ in range(6):
        z = remove_pairs(B,e[:,:,None],w)[:,:,0]
        w = 1./np.hypot(1.,np.linalg.norm(z,axis=1)/.6)
    return z


def drift(x,y):
    """Relative vertical motion per thousand horizontal pixels, using robust slope."""
    x = x*.001
    w = np.ones(len(x))
    for _ in range(6):
        u = x-np.average(x,weights=w)
        v = y-np.average(y,weights=w)
        a = (u*w)@v/((u*w)@u)
        w = 1./np.hypot(1.,(v-a*u)/.4)
    return a


def motion_checks(job,models,common):
    from dataclasses import replace
    t,p,e,d = job.texture
    j,k = t[:,:2].astype(int).T
    B = pair_design(t,p)
    paired = [dict(name=job.v.name,pg=job.v.pg,mount=job.v.mount,frame=int(a),next_frame=int(b),
                   pts=int(job.c.pts[a]),next_pts=int(job.c.pts[b]),n=int(count))
              for (a,b),count in zip(B.pairs,B.count)]
    base_cam = job.start
    poses = base_cam.pose(job.g.core,base_cam.time)
    for r in paired:
        a,b = r["frame"],r["next_frame"]
        for field in ("pan","tilt","log_f"):
            r[field] = poses[field][b]-poses[field][a]
    rig = models["combined"][1].rig
    options = {k:c for k,(_,c) in models.items()}
    for key,slots in (("timing",[37]),("radial",[31,32]),("tangent",[35,36])):
        r = base_cam.rig.copy()
        r[slots] = rig[slots]
        options[key] = replace(base_cam,rig=r)
    options["p1_zero"] = altered(base_cam,np.r_[-base_cam.rig[35],np.zeros(4)])
    options["transfer"] = altered(base_cam,np.r_[common,np.zeros(4)])
    options["far"] = base_cam
    reports = []
    full = {}
    for key,c in options.items():
        q,ok,_ = transfer(job.g,c,j,k,t[:,2:4],key=="far")
        require(ok.all(),("invalid texture transfer",job.v.name,key,int((~ok).sum())))
        y = t[:,4:6]-q
        z = affine_residual(B,y)
        dist = np.linalg.norm(z,axis=1)
        for a,r in enumerate(paired):
            take = B.ix==a
            r[key] = drift(t[take,2],y[take,1])
        tail = np.array([r[key] for r in paired])
        reports.append(dict(name=job.v.name,mode=key,n=len(j),pairs=len(paired),
                            raw_p95=np.percentile(np.linalg.norm(y,axis=1),95),
                            shape_median=np.median(dist),shape_p95=np.percentile(dist,95),
                            slope_median=np.median(abs(tail)),slope_p95=np.percentile(abs(tail),95)))
        if key in models:
            full[key] = np.c_[dist,np.linalg.norm(y,axis=1)]
    estimates = []
    for domain,use in (("all",j>=0),("free_rotation",j>=0),("early",k<np.median(k)),("late",j>=np.median(j)),
                       *((str(n),k-j==n) for n in np.unique(k-j))):
        if not use.any():
            continue
        T = [v[use] for v in (t,p,e,d)]
        single = estimate(*T,[0])
        all_lens = estimate(*T,list(range(len(SLOTS))),twist=domain=="free_rotation")
        estimates.append(dict(name=job.v.name,domain=domain,
                              points=int(use.sum()),p1_only=single[0],initial=base_cam.rig[35],
                              **dict(zip(PARAMS,all_lens))))
    metrics = {k:np.column_stack([full[m][:,i] for m in models]) for i,k in enumerate(
        ("texture_shape","texture_raw"))}
    metrics["texture_slope"] = np.array([[r[m] for m in models] for r in paired])
    return reports,paired,estimates,metrics


def stripe_grid(d,models):
    observed = []
    for _,cam in models.values():
        q = evaluate(d.g,cam,d.key,d.j,d.x,d.u,d.m)
        require(q.good.all(),"stripe no longer projects at the measured column")
        observed.append(d.y-q.y)
    return np.column_stack(observed)


def source_pairs(d,errors,models):
    """Select identical sensor columns throughout the sweep before any trial is scored."""
    frames = np.unique(d.j)
    bins = np.array_split(frames,3)
    keep = np.array([x for x in np.unique(d.x) if all(
        np.count_nonzero((d.x==x)&np.isin(d.j,b))>=.75*len(b) for b in bins)])
    use = np.isin(d.x,keep)
    for i,group in enumerate(bins):
        for j in group:
            left,right = [(d.j==j)&use&side for side in (d.x<640,d.x>=1280)]
            if min(left.sum(),right.sum())<2:
                continue
            l,r = [np.median(errors[a],axis=0) for a in (left,right)]
            row = dict(frame=int(j),pts=int(d.c.pts[j]),segment=i+1,left=int(left.sum()),right=int(right.sum()),
                       focal=np.exp(d.p["log_f"][j]),pan=d.p["pan"][j],tilt=d.p["tilt"][j],
                       pan_rate=d.speed[j,0],tilt_rate=d.speed[j,1],zoom_rate=d.speed[j,2],
                       left_y=np.median(d.y[left]),right_y=np.median(d.y[right]),
                       left_station=np.median(d.u[left]),right_station=np.median(d.u[right]))
            row.update(dict(zip(models,l-r)))
            yield row


def profile_data(d,lower):
    i = d.u>=lower
    if not i.any():
        return
    j = d.j[i]
    return NS(name=d.v.name,pg=d.v.pg,mount=d.v.mount,j=j,x=d.x[i],y=d.y[i],u=d.u[i],err=d.error[i],
              shift=d.shift[i],roll=d.roll[i],lens=d.lens[i],speed=d.speed[j],
              pose=np.column_stack([d.p[k][j] for k in ("pan","tilt","log_f")]))


def remove_level(a,group,x,tilt):
    """Project out each exposure's independent intercept, optionally also its best straight line."""
    _,idx,n = np.unique(group,return_inverse=True,return_counts=True)
    idx = idx.ravel()
    def mean(z):
        m = np.zeros((len(n),z.shape[1]))
        np.add.at(m,idx,z)
        return (m/n[:,None])[idx]
    out = a-mean(a)
    if tilt:
        dx = x[:,None]-mean(x[:,None])
        out -= dx*mean(out*dx)/np.maximum(mean(dx*dx),1.e-12)
    return out


def profile_model(profiles,cfg,focus):
    """Separate within-frame curvature from apparent tilt. Pooled and independent programmes are diagnostics."""
    from scipy.interpolate import BSpline
    fields = ("x","y","u","err","shift","roll","pose","speed","lens")
    s = NS(**{k:np.concatenate([getattr(d,k) for d in profiles]) for k in fields})
    shot = np.repeat(np.arange(len(profiles)),[len(d.x) for d in profiles])
    j = np.concatenate([d.j for d in profiles])
    group = np.c_[shot,j]
    _,idx,n = np.unique(group,axis=0,return_inverse=True,return_counts=True)
    idx = idx.ravel()
    lo,hi = np.full(len(n),np.inf),np.full(len(n),-np.inf)
    np.minimum.at(lo,idx,s.x)
    np.maximum.at(hi,idx,s.x)
    eligible = (n[idx]>=6)&((hi-lo)[idx]>=220.)
    peer = np.array([d.pg!=focus.v.pg for d in profiles])[shot]
    mount = np.array([d.mount==focus.v.mount for d in profiles])[shot]
    focus_mask = np.array([d.name==focus.v.name for d in profiles])[shot]
    target = profiles[next(i for i,d in enumerate(profiles) if d.name==focus.v.name)]
    require(len(target.j)==len(focus.j) and np.array_equal(target.j,focus.j),"stripe support too short")
    start,step = cfg["station_min"],cfg["pitch"]
    knots = start+step*np.arange(-3,int(np.ceil((1.-start)/step))+4)
    spline = BSpline.design_matrix(s.u,knots,3).toarray()
    roll = s.roll[:,None]
    position = np.c_[s.pose[:,:2],s.pose[:,2]-np.log(12000.)]
    maps = dict(offset=roll,aim=np.c_[roll,roll*position[:,:2]*10.],
                focal=np.c_[roll,roll*position[:,2:]],speed=np.c_[roll,roll*s.speed*10.],
                pan_speed=np.c_[roll,roll*s.speed[:,:1]*10.],
                row=np.c_[roll,roll*((s.y-540.)/540.)[:,None]],
                lens=s.lens[:,[0,11,12,13,14]]*[5.,40.,40.,20.,20.],
                lateral=spline*s.shift[:,0,None]*20.,vertical=spline*s.shift[:,1,None]*2.)
    maps["surface"] = np.c_[maps["lateral"],maps["vertical"]]
    checks = []
    predictions = dict(surveyed=s.err[focus_mask])
    for model,design0 in maps.items():
        spatial = model in ("lateral","vertical","surface")
        z = remove_level(np.c_[s.err,design0],idx,s.x,spatial)
        for pool,mask in (("same",focus_mask),("other",peer),("pooled",np.ones(len(j),bool))):
            if spatial and pool=="same":
                continue
            use = eligible & mask
            if not spatial:
                use &= mount
            require(use.any(),"missing comparison programmes")
            m,y = z[use,1:],z[use,0]
            unit = np.minimum(1.,6./n[idx[use]])
            w = unit
            for _ in range(5):
                at = m.T*w
                beta = np.linalg.solve(at@m+np.eye(m.shape[1]),at@y)
                w = unit/np.hypot(1.,(y-m@beta)/.85)
            after = s.err-design0@beta
            predictions[model+"_"+pool] = after[focus_mask]
            for tilt in (False,True):
                residual = remove_level(np.c_[s.err,after],idx,s.x,tilt)
                for key,select in (("focus",focus_mask),("all",np.ones(len(j),bool) if spatial else mount)):
                    good = eligible&select
                    r = dict(model=model,calibration=pool,group=key,term="curve" if tilt else "relative",
                             training_frames=len(np.unique(idx[use])),frames=len(np.unique(idx[good])))
                    checks.append(base.score(r,residual[good],("before","after")))
    fixed = list(source_pairs(focus,np.column_stack(list(predictions.values())),predictions))
    return checks,fixed


def replay(v,out,job,models,ctx,spec,cfg,data,old,theta,modes):
    """Use exactly the previous measurement population, including unchanged cameras."""
    obs = height.obs
    if job is None:
        g,c,cm,b = base.panel.setup(v,out)
        ch = height.chart(g,v.w["metres"],ctx.plan,spec)
        models = {"surveyed":(theta,cameras(v,c,out))}
    else:
        g,c,cm,b,ch = job.g,job.c,job.cm,job.clock,job.chart
        require(tuple(models)==modes, "different sweep model order")
    g.core.motion_projection_threads = 1
    info = obs.clock(v,g,cm,b,ch,models,ctx.plan)
    info["active"] = int(job is not None)
    for key in ("frames","middle","rows","added","visible","visible_mid"):
        require(int(old[key])==info[key], ("different clock",v.name,key))
    for key in ("surveyed_camera","surveyed_camera_mid","surveyed_panel","surveyed_panel_mid"):
        if old.get(key):
            require(abs(float(old[key])-info[key])<1.e-5, ("different reference camera",v.name,key))
    active = bool(int(old["active"]))
    total,checks = obs.raw_scores(v,out,g,c,cm,ctx,models,spec,active)
    require(total==info["rows"],("lost raw samples",v.name))
    if active:
        checks.update(obs.verified(job or NS(v=v,g=g,c=c,chart=ch),models,data)[0])
    if job is not None:
        checks.update(obs.outside(job,models))
        if hasattr(job,"stripe"):
            checks.update(obs.stripe_scores(job.stripe,models))
        checks.update(job.extra)
    d = readings(v,out)
    detail = NS(profile=None,focus=None,fixed=[])
    if d is not None:
        checks["grid"] = stripe_grid(d,models)
        detail.profile = profile_data(d,cfg["station_min"])
        if v.name==spec["stripe"]["shot"]:
            detail.focus = d
            detail.fixed = list(source_pairs(d,checks["grid"],models))
    if job is None:
        checks = {k:np.broadcast_to(a,(len(a),len(modes))) for k,a in checks.items()}
        for k,val in list(info.items()):
            if k.startswith("surveyed_"):
                info.update({m+k[len("surveyed"):]:val for m in modes[1:]})
    return info,checks,detail


def verify(tested,metrics,parent,fixed):
    load = base.motion.base.corners.read_rows
    old = read(parent/"summary.json")["totals"]
    fields = ("frames","middle","rows","added","visible","visible_mid")
    counts = {k:sum(int(r[k]) for r,_,_ in tested) for k in fields}
    counts.update(shots=len(tested),programmes=len({r["pg"] for r,_,_ in tested}),held_out=old["held_out"])
    require(counts["held_out"]==0 and all(v==old[k] for k,v in counts.items()), "incomplete exposure replay")
    lookup = {(r["group"],r["target"]):r for r in metrics}
    prior = [r for r in load(parent/"metrics.csv") if r["group"]!="active"]
    for r in prior:
        a = lookup[r["group"],r["target"]]
        require(int(r["n"])==a["n"] and all(abs(float(r[k])-a[k])<1.e-5 for k in
                ("surveyed_median","surveyed_p95")), ("changed parent population",r["group"],r["target"]))
    witness = load(parent/"stripe_fixed_columns.csv")
    require(len(witness)==len(fixed)>0,"missing column pairs")
    for a,b in zip(witness,fixed):
        require(all(int(a[k])==b[k] for k in ("pts","segment","frame")) and
                int(a["nl"])==b["left"] and int(a["nr"])==b["right"] and
                abs(float(a["surveyed"])-b["surveyed"])<.001,("different stripe pairs",b["pts"]))
    counts.update(verified=len(prior),fixed=len(fixed),active=sum(r["active"] for r,_,_ in tested),
                  matches=lookup["all","texture_raw"]["n"],pairs=lookup["all","texture_slope"]["n"],
                  grid=lookup["all","grid"]["n"])
    return counts
