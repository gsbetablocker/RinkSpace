"""Continuous PTZ against an inferred sensor clock with immutable presentation ticks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import ptz_curve_repair as curve, ptz_panel_sweep as fit, ptz_focal_transfer as source
from ..review import ptz_exposure_clock as review
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays

base = fit.base
height = fit.height
obs = height.obs
image = fit.image


def retime(c,change,period,relax=None,row_offset=None):
    """Keep the original pose at each reference row, by default the frame centre.

    Shift the untouched knots, then solve local minimum bending with global equality
    constraints. Padding and distant high-frequency controls are anchored, not refitted.
    """
    change = np.asarray(change)
    require(change.shape==(len(c.pts)-1,) and period>0 and np.isfinite(change).all() and
            np.array_equal(change,np.rint(change)) and (np.diff(c.time)>0).all(),"invalid exposure edits")
    if relax is None:
        relax = change!=0
    require(relax.shape==change.shape and np.all(relax|(change==0)),"lost changed time slot")
    if not np.any(relax):
        return c
    offset = np.r_[0,change.cumsum()]*period
    t = c.time+offset
    span = np.diff(t)
    require((span>=-1.e-10).all(),"time reversal")
    for j in np.flatnonzero(abs(span)<1.e-10):
        t[j+1] = t[j]
    shift = offset/c.dt
    require(abs(shift-np.rint(shift)).max()<1.e-8,"changes must preserve the camera knot lattice")
    x = (c.time-c.first)/c.dt
    u = x+np.rint(shift)
    n = len(c.ctrl)+int(round(shift[-1]))
    k = np.arange(n,dtype=float)
    src = k-np.interp(k,u,shift)
    seed = np.column_stack([np.interp(src,np.arange(len(col)),col) for col in c.ctrl.T])
    trial = replace(c,time=t,ctrl=seed)
    row = np.zeros_like(t) if row_offset is None else np.asarray(row_offset)
    require(row.shape==t.shape and np.all(abs(row)<=abs(c.rig[37])*.5+1.e-10)
            and np.all(np.diff(t+row)>=0.) and not np.any(np.diff(row)[np.diff(t)==0.]),
            "invalid sensor row anchor")
    times,ix,count = np.unique(t+row,return_inverse=True,return_counts=True)
    target = np.zeros((len(times),3))
    np.add.at(target,ix,curve.spline_basis(c,c.time+row)@c.ctrl)
    target /= count[:,None]
    E = curve.spline_basis(trial,times)
    active = np.zeros(n,bool)
    for j in np.flatnonzero(relax):
        active |= (k>=u[j]-4*period/c.dt)&(k<=u[j+1]+4*period/c.dt)
    D = sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format="csr")
    D = D[active[1:-1]&(k[1:-1]>=u[0]-1)&(k[1:-1]<=u[-1]+1)]
    H = D.T@D
    K = H+sparse.diags(np.where(active,1.e-9,1.))
    factor = splu(sparse.bmat([[K,E.T],[E,None]],format="csc"))
    delta = factor.solve(np.vstack((-H@seed,target-E@seed)))[:n]
    ctrl = seed+delta
    require(np.isfinite(ctrl).all() and abs(E@ctrl-target).max()<1.e-9,"exposure centre drift")
    return replace(trial,ctrl=ctrl)


def initial(v,c,zdir,fixes):
    if v.name not in fixes:
        return c
    folder = zdir/"repair"/fixes[v.name]
    return source.restore(folder/"solution"/"repair"/(v.name+".npz"),NS(v=v,c=c))


def evidence(views,out,zdir,workers):
    review.collect(views,out,workers)
    (out/"extra").mkdir(exist_ok=True)
    old = base.motion.base.corners.read_rows(zdir/"steps.csv")
    repairs = read(zdir/"repair"/"summary.json")["trials"]
    fixes = {r["name"]:k for k,r in repairs.items()}
    require(len(fixes)==len(repairs),"multiple independent edits require joint replay")
    def one(v):
        m = review.measure(v,out,zdir,[r for r in old if r["name"]==v.name])
        c = v.camera()
        m.start = initial(v,c,zdir,fixes)
        # A gap can already have the right duration but a completely unconstrained interior.
        m.delta = m.change
        m.change = m.delta!=0
        for r in m.rows:
            j = r["frame"]
            if r["kind"]=="existing":
                m.change[j] = True
            elif (r["kind"]=="unchanged" and j in (0,len(c.pts)-2)
                    and r["matches"]>=20 and r["cells"]>=3
                    and curve.intervals(c)["sampled"][j]>8.):
                m.change[j] = True
                r["kind"] = "cut"
        m.timed = retime(m.start,m.delta,m.period,m.change)
        return v.name,m
    with ThreadPoolExecutor(workers) as pool:
        return dict(pool.map(one,views))


def penalty(c,B,motion_px,anchor=1.):
    t = np.sort(np.r_[c.time,.5*(c.time[1:]+c.time[:-1])])
    U = curve.spline_basis(c,t)
    f = np.exp(U@c.ctrl[:,2])
    scale = sparse.diags(np.c_[f,f,np.full(len(t),900.)].ravel())
    pose = (scale@sparse.kron(U,sparse.eye(3),format="csr")@B).tocsr()
    diff = pose[3:]-pose[:-3]
    return (anchor*(pose.T@pose)+2./motion_px**2*(diff.T@diff)+sparse.eye(B.shape[1])*.01).tocsr()


def window(c,m):
    # The entire cubic halo, including readout at the extreme rows, enters the material objective.
    t = c.first+c.dt*np.arange(len(c.ctrl))
    free = np.zeros(len(t),bool)
    for j in np.flatnonzero(m.change):
        free |= (t>=c.time[j]-3*m.period-1.e-9)&(t<=c.time[j+1]+3*m.period+1.e-9)
    d = np.min(abs(c.time[:,None]-t[free]),axis=1)
    take = d<=2*c.dt+abs(c.rig[37])*.5+1.e-9
    B = sparse.kron(sparse.eye(len(t),format="csr")[:,free],sparse.diags([1.,1.,3.]),format="csr")
    return B,take


def cut_anchor(m,blocks,precision):
    """Stabilize one-sided interpolation at the sensor rows which actually constrain the pan."""
    offset = np.zeros_like(m.timed.time)
    support = 1.
    for event in m.rows:
        if event["kind"]!="cut":
            continue
        j = event["frame"]
        lo,hi = max(0,j-3),min(j+5,len(offset))
        columns = [r.uv[(r.j>=lo)&(r.j<hi)&(r.group==2)&(r.weight>0.)&
                        (r.fixed|(abs(r.n[:,0])>.8)),1] for r in blocks if r.name=="current"]
        if not columns or sum(map(len,columns))<20:
            continue
        y = float(np.clip(np.median(np.concatenate(columns)),0.,1079.))
        offset[lo:hi] = (y/1079.-.5)*m.start.rig[37]
        support = min(support,event["cells"]/24.)
    if not offset.any():
        return m.timed,precision
    return retime(m.start,m.delta,m.period,m.change,offset),precision*support


def adjust(v,m,out,ctx,spec,params):
    """Reconcile row motion at each gap using the original absolute and relative measurements."""
    if not m.change.any():
        return m.timed
    c = m.timed
    B,take = window(c,m)
    g,work,_,b = base.panel.setup(v,out)
    sites,_,counts,_,_ = base.sites(v,g,work,out,ctx.cfg,ctx.spec,ctx.risks[v.name],base.house.equations(v))
    require(counts["rows"]==int(b["rows"]) and counts["added"]==int(b["added"]),"changed local population")
    blocks = []
    for row in sites:
        if not take[row.j].any():
            continue
        r = source.subset(row,take[row.j])
        ch = height.chart(r.g,v.w["metres"],ctx.plan,spec)
        r.partitions = height.tagged(ch,r,r.name)
        blocks.append(r)
    ix = m.points[:,0].astype(int)
    tracks = m.points[take[ix]|take[ix+1]]
    theta = np.array(spec["reference_mm"],float)
    c,precision = cut_anchor(m,blocks,params["precision"])
    # Sub-exposure knots may have null modes at every centre and midpoint.
    # Regularize the *change* at all knots, in focal-scaled image units.
    f = np.exp(c.ctrl[:,2])
    pixel = sparse.diags(np.c_[f,f,np.full(len(f),900.)].ravel())@B
    second = pixel[6:]-2*pixel[3:-3]+pixel[:-6]
    prior = penalty(c,B,1.,params["anchor"])+pixel.T@pixel+8.*(second.T@second)
    job = NS(g=g,m=v.w["metres"],parent=c,B=B,blocks=blocks,aux=[],obs=None,anchor=prior.tocsr())
    x = np.zeros(B.shape[1])
    for _ in range(params["iterations"]):
        parent = height.camera(job,x,0.)
        job.contours = [curve.relative_motion(g,parent,tracks,precision)]
        cost,_,_,sol = height.normal(job,x,0.,theta)
        for size in (1.,.5,.25,.125,0.):
            trial = x+size*sol[:,0]
            value = height.normal(job,trial,0.,theta,False)
            if value<=cost:
                break
        require(np.isfinite(value) and value<=cost,"invalid local motion objective")
        x = trial
        if not size:
            break
    return height.camera(job,x,0.)


def store_camera(v,out,mode,c,signature):
    path = out/"solution"/mode/(v.name+".npz")
    require(path.resolve()==path and path.is_relative_to(out),"invalid camera output")
    path.parent.mkdir(parents=True,exist_ok=True)
    old = v.camera()
    tb = v.w["tb"]
    require(np.array_equal(old.pts,c.pts),"changed source ticks")
    base.house.save(path,ctrl=c.ctrl,rig=c.rig,time=c.time,first=c.first,dt=c.dt,pts=c.pts,
                    source_time=(c.pts-c.pts[0])*tb[0]/tb[1],prior_time=old.time,
                    source=v.w["source_sha256"],tb=tb,field=v.w["field"],camera=v.camera_sha,
                    stamp=signature)
    return path


def restore(v,path,stamp):
    z = arrays(path)
    c = v.camera()
    require(str(z["camera"])==v.camera_sha and str(z["source"])==v.w["source_sha256"] and
            np.array_equal(c.pts,z["pts"]) and np.array_equal(c.time,z["prior_time"]) and
            np.array_equal(z["tb"],v.w["tb"]) and str(z["field"])==v.w["field"] and
            str(z["stamp"])==stamp and c.first==z["first"] and c.dt==z["dt"] and
            np.isfinite(z["ctrl"]).all() and np.isfinite(z["rig"]).all() and (np.diff(z["time"])>=0.).all(),
            ("different clock solution",v.name))
    return replace(c,ctrl=z["ctrl"],rig=z["rig"],time=z["time"])


def local_solve(views,out,ledger,ctx,spec,params,workers):
    key = review.local.source_key(evidence,retime,window,cut_anchor,adjust,penalty,curve.relative_motion,review.measure,
                                  review.multiplier,review.classify,height.normal)
    common = str((key,params,spec["reference_mm"],digest(out.parent/"panel_sweep"/"steps"/"repair"/"summary.json")))
    def one(v):
        m = ledger[v.name]
        stamp = common+getattr(m,"cut_stamp","")
        if not m.change.any():
            m.local = m.timed
            return []
        path = out/"solution"/"local"/(v.name+".npz")
        if not path.exists() or str(arrays(path)["stamp"])!=stamp:
            trial = adjust(v,m,out,ctx,spec,params)
            g,_,_,b = base.panel.setup(v,out)
            review.path_uv(g,trial,b)
            store_camera(v,out,"local",trial,stamp)
        m.local = restore(v,path,stamp)
        require(np.array_equal(m.local.time,m.timed.time),"wrong local time")
        g,c,_,b = base.panel.setup(v,out)
        return review.motion(g,c,b,m,dict(working=c,clock=m.timed,local=m.local))[0]
    with ThreadPoolExecutor(workers) as pool:
        rows = [r for batch in pool.map(one,views) for r in batch]
    csv_file(out/"local.csv",rows)
    return rows


def prepare(v,m,out,ctx,spec,data,params):
    j = height.ready(height.prepare(v,out,ctx,spec),data,spec)
    if v.name==spec["stripe"]["shot"]:
        j = height.stripe_job(j,data,spec,spec["stripe"],out)
        require(digest(out/"stripe.npz")==digest(out.parent/"panel_height"/"stripe.npz"),"changed paint sample")
    j.parent = m.local
    j.B = base.house.basis(m.local,v.settings["step_seconds"])
    j.anchor = penalty(m.local,j.B,v.settings["motion_px"])
    j.texture = image.texture(j.g,m.local,out.parent/"panel_sweep"/"texture"/(v.name+".npz"))
    j.lens = fit.texture_prior(j.texture)
    j.contours = j.contours+[curve.relative_motion(j.g,m.local,m.points,params["precision"])]
    return j


def layout(jobs,locked):
    """Four lens terms per shot, one actual row interval per physical camera."""
    mounts = {}
    n = len(jobs)*4
    for j in jobs:
        ms = j.parent.rig[37]
        key = j.v.mount
        if key in mounts:
            require(abs(mounts[key]-ms)<1.e-10,"different initial readout on shared mount")
        mounts[key] = ms
    maps = []
    for k,j in enumerate(jobs):
        a = np.zeros((5,n+(0 if locked else len(mounts))))
        a[:4,k*4:k*4+4] = np.eye(4)
        if not locked:
            a[-1,n+list(mounts).index(j.v.mount)] = 1.
        maps.append(a)
    return maps,np.array(list(mounts.values()))


def bounded(h,b,x,intervals,limits):
    """Enumerate the small readout active set. Recondition all free optical terms on each face."""
    from itertools import product
    n = len(x)-len(intervals)
    low,high = (np.array(limits)[:,None]*.001-intervals)/image.SCALES[-1]-x[n:]
    candidates = []
    for state in product((0,-1,1),repeat=len(intervals)):
        state = np.array(state,dtype=int)
        free = np.r_[np.ones(n,bool),state==0]
        d = np.r_[np.zeros(n),np.where(state<0,low,high)]
        d[free] = np.linalg.solve(h[np.ix_(free,free)],b[free]-h[np.ix_(free,~free)]@d[~free])
        if ((d[n:]>=low-1.e-10)&(d[n:]<=high+1.e-10)).all():
            candidates.append((.5*d@h@d-b@d,d))
    require(candidates,"no physical readout step")
    return min(candidates,key=lambda r:r[0])[1]


def guarded(job,precision):
    """Fit measured multi-frame displacements at their own rows with bounded pair weights."""
    from .ptz_resection import navigation_xyz
    t,p,e,_ = job.texture
    D = image.pair_design(t,p)
    i,k = t[:,:2].astype(int).T
    origin = t[:,2:4]
    cam = job.parent
    pose = cam.pose(job.g.core,cam.time[i]+cam.rig[37]*(origin[:,1]/1079.-.5))
    xyz = navigation_xyz(job.g.board,pose,origin)
    frame,world = np.r_[i,k],np.vstack((xyz,xyz))
    ref = cam.project(job.g.core,frame,world)
    require(not ref["status"].any() and np.linalg.norm(ref["uv"][:len(t)]-origin,axis=1).max()<.01,
            "invalid texture link")
    eye = sparse.eye(2*len(t),format="csr")
    op = sparse.hstack((-eye,eye),format="csr")
    robust = 1./np.hypot(1.,np.linalg.norm(image.affine_residual(D,e),axis=1))
    weight = precision*robust/np.bincount(D.ix,weights=robust)[D.ix]
    change = (t[:,4:6]-origin).ravel()-op@ref["uv"].ravel()
    link = NS(j=frame,xyz=world,ref=ref["uv"],obs=change,matrix=op,weight=np.repeat(weight,2))
    return NS(**dict(vars(job),contours=job.contours+[link]))


def solve(jobs,pool,spec,params,mode):
    """Alternate exact PTZ Schur steps for shared geometry and for lens plus common readout."""
    locked = mode=="locked"
    if mode=="guarded":
        jobs = [guarded(j,params["track_precision"]) for j in jobs]
    maps,tau = layout(jobs,locked)
    theta = np.array(spec["reference_mm"],float)
    ref = theta.copy()
    geom = 1./np.square(spec["prior_mm"])
    x = np.zeros(maps[0].shape[1])
    precision = np.zeros((len(x),len(x)))
    trend = np.zeros_like(x)
    for j,M in zip(jobs,maps):
        h,b = fit.calibration(j,"combined",params)
        precision += M.T@h@M
        trend += M.T@b
    motion = [np.zeros(j.B.shape[1]) for j in jobs]
    history = []
    seq = range(len(jobs))

    def work(i):
        j = jobs[i]
        c = image.altered(j.parent,(maps[i]@x)*image.SCALES)
        return NS(**dict(vars(j),parent=c))

    def objective(i):
        return height.normal(work(i),motion[i],0.,theta,False)

    def score():
        return sum(pool.map(objective,seq))+.5*geom@(theta-ref)**2+.5*x@precision@x-trend@x

    def optics(i):
        cam = height.camera(work(i),motion[i],0.)
        return fit.equations(jobs[i],cam,theta,motion[i])

    def geometry(i):
        return height.normal(work(i),motion[i],0.,theta)[1:]

    cost = score()
    for it in range(params["iterations"]):
        for material in (True,False):
            parts = list(pool.map(geometry if material else optics,seq))
            if material:
                transfer = [np.eye(height.N+1,height.N)]*len(jobs)
                h,b = np.diag(geom),geom*(ref-theta)
            else:
                transfer = maps
                h,b = precision.copy(),trend-precision@x
            for (mat,y,_),M in zip(parts,transfer):
                h += M.T@mat@M
                b += M.T@y
            if material and mode=="guarded":
                free = [0,1,5,6,7]
                d = np.zeros_like(b)
                d[free] = np.linalg.solve(h[np.ix_(free,free)],b[free])
            else:
                d = np.linalg.solve(h,b) if material or locked else bounded(h,b,x,tau,params["readout_ms"])
            dl = [s@np.r_[1.,M@d] for (_,_,s),M in zip(parts,transfer)]
            old,t0,l0 = x,theta,motion
            for scale in (1.,.5,.25,.125,.0625,.03125,0.):
                if material:
                    theta = t0+scale*d
                else:
                    x = old+scale*d
                motion = [a+scale*b0 for a,b0 in zip(l0,dl)]
                value = score()
                if value<=cost:
                    break
            require(np.isfinite(value) and value<=cost,"joint descent failed")
            history.append(dict(mode=mode,iteration=it+1,block="geometry" if material else "optics",
                                before=cost,after=value,scale=scale,**dict(zip(height.PARAMS,theta))))
            cost = value
        print(mode,it+1,round(cost,2),theta.round(2),flush=True)
    return theta,[height.camera(work(i),motion[i],0.) for i in seq],history


def rigid(jobs,pool,spec,params):
    """Control restricted to the shared cap and continuous poses at fixed rig and print."""
    group = [guarded(j,params["track_precision"]) for j in jobs]
    def block(j):
        return height.normal(j,np.zeros(j.B.shape[1]),0.,np.array(spec["reference_mm"],float))
    x,cameras,history = height.solve(group,pool,spec,"cap",list(pool.map(block,group)))
    return x[:height.N],cameras,[dict(r,mode="rigid") for r in history]


def candidate(jobs,pool,out,spec,params,mode):
    dest = out/"solution"/mode
    dest.mkdir(parents=True,exist_ok=True)
    trace = dest/"fit.json"
    key = review.local.source_key(prepare,layout,bounded,guarded,solve,penalty,fit.equations,fit.calibration,
                                  fit.texture_prior,height.normal,fit.material)
    inputs = {j.v.name:digest(out/"solution"/"local"/(j.v.name+".npz")) for j in jobs}
    if mode=="rigid":
        key += review.local.source_key(rigid,height.solve)
    stamp = str((mode,key,params,inputs,spec,digest(out.parent/"panel_sweep"/"summary.json")))
    if trace.exists() and read(trace)["stamp"]==stamp:
        data = read(trace)
    else:
        theta,cams,log = rigid(jobs,pool,spec,params) if mode=="rigid" else solve(jobs,pool,spec,params,mode)
        files = [store_camera(j.v,out,mode,c,stamp) for j,c in zip(jobs,cams)]
        data = dict(stamp=stamp,geometry=theta.tolist(),history=log,files={p.name:digest(p) for p in files})
        save_json(trace,data)
    require(all(digest(dest/k)==h for k,h in data["files"].items()),"changed joint camera")
    models = {j.v.name:restore(j.v,dest/(j.v.name+".npz"),stamp) for j in jobs}
    return np.array(data["geometry"]),models,data["history"]


def joint(views,out,ledger,ctx,spec,params,data,workers):
    index = {v.name:v for v in views}
    names = params["shots"]
    require(len(set(names))==len(names) and set(names)<=index.keys(),"missing camera for joint solve")
    def build(name):
        return prepare(index[name],ledger[name],out,ctx,spec,data,params["joint"])
    with ThreadPoolExecutor(workers) as pool:
        jobs = list(pool.map(build,names))
        trials = {}
        for mode in ("joint","locked","guarded","rigid"):
            trials[mode] = candidate(jobs,pool,out,spec,params["joint"],mode)
    return {j.v.name:j for j in jobs},trials


def replay(views,out,ledger,ctx,spec,data,jobs,trials,workers,limits):
    load = base.motion.base.corners.read_rows
    prior = {r["name"]:r for r in load(out.parent/"panel_height"/"clock.csv")}
    ref = np.array(spec["reference_mm"],float)
    modes = ("working","clock","local",*trials)
    def one(v):
        name = v.name
        m = ledger[name]
        cam = v.camera()
        models = dict(working=(ref,cam),clock=(ref,m.timed),local=(ref,m.local))
        if not m.change.any():
            require(np.array_equal(cam.ctrl,m.local.ctrl),"missing source time adjustment")
            models["clock"] = models["local"] = models["working"]
        for mode,(theta,cams,_) in trials.items():
            models[mode] = (theta,cams.get(name,models["local"][1]))
        return review.replay(v,out,jobs.get(name),models,m,ctx,spec,data,prior[name])
    order = sorted(views,key=lambda v:v.name not in jobs)
    with ThreadPoolExecutor(workers) as pool:
        tested = list(pool.map(one,order))
    selection = []
    for info,checks,detail in tested:
        name = info["name"]
        decision = review.selection(name,ledger[name],detail,limits)
        selection.append(decision)
        index = modes.index("local" if decision["action"]=="local" else "working")
        for k,y in checks.items():
            checks[k] = np.column_stack((y,y[:,index]))
    metrics = list(obs.metrics(tested,(*modes,"selected")))
    tables = {key:[r for _,_,d in tested for r in getattr(d,key)] for key in ("motion","windows","fixed","cross")}
    tables.update(metrics=metrics,clock=[r for r,_,_ in tested],
                  history=[r for _,_,log in trials.values() for r in log])
    rigs = []
    for name,j in jobs.items():
        for mode,c in [("working",j.c)]+[(mode,cams[name]) for mode,(_,cams,_) in trials.items()]:
            rigs.append(dict(name=name,mount=j.v.mount,mode=mode,**dict(zip(image.PARAMS,c.rig[image.SLOTS]))))
    tables["rig"] = rigs
    tables["selection"] = selection
    by_name = {r["name"]:r["action"] for r in selection}
    def bounds(v):
        c = v.camera()
        m = ledger[v.name]
        before = curve.intervals(c)
        candidate = curve.intervals(m.local) if m.change.any() else before
        chosen = candidate if by_name[v.name]=="local" else before
        entry = dict(name=v.name,action=by_name[v.name])
        for label,a in (("working",before),("local",candidate),("selected",chosen)):
            j = int(a["sampled"].argmax())
            entry.update({label+"_pts":int(c.pts[j]),label+"_next_pts":int(c.pts[j+1]),
                          label+"_sampled":a["sampled"][j],label+"_reverse":a["reverse_bound"].max()})
        return entry
    with ThreadPoolExecutor(workers) as pool:
        tables["interval_bounds"] = list(pool.map(bounds,views))
    for key,rows in tables.items():
        csv_file(out/(key+".csv"),rows)
    counts = review.verify(tested,metrics,out,tables["fixed"])
    return counts,tables


def selected_camera(v,out):
    """Read one screened trial for comparison. No implicit override of the registered camera."""
    proof = read(out/"summary.json")
    require(digest(out/"selection.csv")==proof["files"]["selection.csv"],"changed trial selection")
    matches = [r for r in base.motion.base.corners.read_rows(out/"selection.csv") if r["name"]==v.name]
    require(len(matches)==1,"unlisted camera")
    row = matches[0]
    require(row["action"] in ("local","working","review"),"unknown clock decision")
    if row["action"]!="local":
        return v.camera()
    key = "solution/local/"+v.name+".npz"
    path = out/key
    require(digest(path)==proof["files"][key],"changed selected spline")
    return restore(v,path,str(arrays(path)["stamp"]))


def run(args):
    cv2.setNumThreads(1)
    curve.run_motion_repair(args)
    views,ref = review.local.view_pool(args)
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()
    out = folder/"exposure_clock"
    require(out.resolve()==out,"invalid exposure clock path")
    out.mkdir(exist_ok=True)
    zdir = folder/"panel_sweep"/"steps"
    spec = read(root/"ptz_panel_height.json")
    params = read(root/"ptz_exposure_clock.json")
    require(params["schema"]=="rinkspace.ptz-exposure-clock/1","unknown clock settings")
    key = dict(parent=digest(zdir/"repair"/"summary.json"),code=digest(Path(__file__)),
               review=digest(Path(review.__file__)),config=params,material=spec)
    receipt = out/"summary.json"
    result = None
    if receipt.exists():
        result = read(receipt)
        require(all(result["key"][k]==key[k] for k in ("parent","config","material")) and
                all(digest(out/k)==h for k,h in result["files"].items()
                    if result["key"]==key or k.startswith(("screen/","extra/"))),
                "changed exposure clock experiment")
    if result is None or result["key"]!=key:
        workers = args.workers
        ctx = base.context(root,out,read(root/"ptz_panel_depth.json"))
        data = obs.evidence([],folder/"panel_height",ctx.plan,workers)
        ledger = evidence(views,out,zdir,workers)
        for v in views:
            m = ledger[v.name]
            if review.cut_probes(v,out,m):
                m.timed = retime(m.start,m.delta,m.period,m.change)
        timing = review.timing(views,out,ledger,workers)
        local_solve(views,out,ledger,ctx,spec,params["local"],workers)
        jobs,trials = joint(views,out,ledger,ctx,spec,params,data,workers)
        counts,tables = replay(views,out,ledger,ctx,spec,data,jobs,trials,workers,params["limits"])
        counts.update(selected=sum(r["action"]=="local" for r in tables["selection"]),
                      review=sum(r["action"]=="review" for r in tables["selection"]))
        require(len(tables["motion"])==len(timing),"lost local event")
        counts.update(screened=len(timing),supported=sum(r["native"] for r in timing),
                      local_shots=sum(int(m.change.any()) for m in ledger.values()),
                      **{k:sum(r["kind"]==k for r in timing) for k in ("surge","repeat","existing","cut","cut_weak")})
        files = [out/(k+".csv") for k in (*tables,"identities","timing","local")]
        files += list(out.rglob("*.npz"))+list((out/"solution").glob("*/fit.json"))
        result = dict(key=key,totals=counts,registered=False,geometry={k:a.tolist() for k,(a,_,_) in trials.items()},
                      files={p.relative_to(out).as_posix():digest(p) for p in files})
        save_json(receipt,result)
    print("exposure clock",result["totals"],flush=True)
    return 0
