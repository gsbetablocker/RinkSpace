"""Test texture-inferred lens changes against the native, continuous camera and material objective."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.sparse.linalg import splu

from . import ptz_panel_height as height
from ..review import ptz_panel_sweep as image
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_audit import save_json
from ..review.ptz_report import csv_file

base = height.base
OPTICS = [base.SLOTS.index(k) for k in image.SLOTS]
UNITS = image.SCALES/base.UNITS[OPTICS]
DIM = len(OPTICS)
MODES = ("surveyed","texture","material","combined")


def material(job, row, cam, theta):
    """Preserve the signed normals and the separate x and y rows of fixed observations."""
    xyz,_ = height.moved(row,theta)
    fixed = getattr(row,"fixed",np.zeros(len(row.j),bool))
    ii = np.r_[np.arange(len(row.j)),np.flatnonzero(fixed)]
    n = row.n.copy()
    n[fixed] = [1.,0.]
    n = np.vstack([n,np.tile([0.,1.],(fixed.sum(),1))])
    uv,a,d = base.response(job.g,cam,row.j[ii],xyz[ii],n,job.m,job.B)
    return np.sum(n*(row.uv[ii]-uv),axis=1),a,d[:,OPTICS]*UNITS


def texture_prior(T):
    """Profile out frame-pair translation and zoom on surveyed poses. Reproject trials for verification."""
    t,p,e,d = T
    B = image.pair_design(t,p)
    unit = np.minimum(1.,24./B.count[B.ix])
    values = np.concatenate((e[:,:,None],d),axis=2)
    w = unit
    for _ in range(6):
        z = image.remove_pairs(B,values,w)
        y = z[:,:,0].ravel()
        m = z[:,:,1:].reshape(-1,DIM)
        mt = m.T*np.repeat(w,2)
        h,b = mt@m,mt@y
        x = np.linalg.solve(h+np.eye(DIM),b)
        w = unit/np.hypot(1.,np.linalg.norm((y-m@x).reshape(-1,2),axis=1)/.6)
    return h,b


def calibration(job,mode,cfg):
    h,b = job.lens
    # The image-pair fit is a local calibration constraint, evaluated at fixed scene support.
    w = cfg["texture_weight"] if mode=="combined" else 0.
    prior = np.diag((image.SCALES/np.array(cfg["sigma"]))**2)
    return prior+w*h,w*b


def equations(job,cam,theta,local):
    K = job.anchor
    b = -(K@local)
    h = np.zeros((DIM,DIM))
    cross = np.zeros((len(local),DIM))
    rhs = np.zeros(DIM)

    def add(y,a,d,weight,radius=3.):
        nonlocal K
        w = weight if radius is None else weight**2/np.hypot(1.,weight*y/radius)
        m = a.T.multiply(w).tocsr()
        K = K+m@a
        b[:] += m@y
        cross[:] += m@d
        h[:] += d.T@(d*w[:,None])
        rhs[:] += d.T@(w*y)

    for row in job.blocks:
        add(*material(job,row,cam,theta),np.r_[row.weight,row.weight[row.fixed]])
    for row,op,measured,sigma,_ in job.aux:
        y,a,d = material(job,row,cam,theta)
        add(measured+op@y,op@a,op@d,1./sigma,2.)
    for r in job.contours:
        n = np.tile(np.eye(2),(len(r.j),1))
        uv,a,d = base.response(job.g,cam,np.repeat(r.j,2),np.repeat(r.xyz,2,axis=0),n,job.m,job.B)
        add(r.obs-r.matrix@(uv[::2]-r.ref).ravel(),r.matrix@a,r.matrix@(d[:,OPTICS]*UNITS),r.weight,None)
    if job.obs is not None:
        y,a,_ = height.native(job,cam,theta,True)
        step = 1.e-4
        d = np.column_stack([(y-height.native(job,image.altered(cam,dx),theta,False)[0])/step
                             for dx in np.diag(image.SCALES*step)])
        op = job.obs.op
        add(op@y,op@a,op@d,job.obs.weight,2.)
    sol = splu(K.tocsc()).solve(np.c_[b,-cross])
    return h+cross.T@sol[:,1:],rhs-cross.T@sol[:,0],sol


def bounded(h,b,delta,low,high):
    """Only the physical row interval is bounded. Keep other parameters conditional on that choice."""
    step = np.linalg.solve(h,b)
    fixed = np.clip(delta[-1]+step[-1],low,high)-delta[-1]
    if abs(fixed-step[-1])>1.e-12:
        step[-1] = fixed
        step[:-1] = np.linalg.solve(h[:-1,:-1],b[:-1]-h[:-1,-1]*fixed)
    return step


def solve(job,theta,cfg,mode):
    optical,trend = calibration(job,mode,cfg)
    interval = (np.array(cfg["readout_ms"])*.001-job.c.rig[37])/image.SCALES[-1]
    delta = np.zeros(DIM)
    if mode=="texture":
        delta[0] = job.p1/image.SCALES[0]
    local = np.zeros(job.B.shape[1])
    history = []

    def work(x):
        return NS(**dict(vars(job),parent=image.altered(job.c,x*image.SCALES)))

    def objective(x,l):
        value = height.normal(work(x),l,0.,theta,False)
        return value+.5*x@optical@x-x@trend

    cost = objective(delta,local)
    for i in range(cfg["iterations"]):
        current = work(delta)
        cam = height.camera(current,local,0.)
        if mode=="texture":
            _,_,_,s = height.normal(current,local,0.,theta)
            dx,dl = np.zeros_like(delta),s[:,0]
        else:
            h,b,s = equations(job,cam,theta,local)
            dx = bounded(h+optical,b+trend-optical@delta,delta,*interval)
            dl = s@np.r_[1.,dx]
        for scale in (1.,.5,.25,.125,.0625,.03125,.015625,0.):
            x,l = delta+scale*dx,local+scale*dl
            trial = objective(x,l)
            if trial<=cost:
                break
        require(np.isfinite(trial) and trial<=cost,"invalid sweep descent")
        history.append(dict(name=job.v.name,mode=mode,iteration=i+1,scale=scale,before=cost,after=trial,
                            **dict(zip(image.PARAMS,x*image.SCALES))))
        delta,local,cost = x,l,trial
        if not scale:
            break
    return height.camera(work(delta),local,0.),history


def prepare(v,out,ctx,spec,config):
    j = height.ready(height.prepare(v,out,ctx,spec),config.data,spec)
    if v.name==spec["stripe"]["shot"]:
        j = height.stripe_job(j,config.data,spec,spec["stripe"],out)
        require(digest(out/"stripe.npz")==digest(out.parent/"panel_height"/"stripe.npz"),"different witness")
    j.parent = j.c
    j.start = image.cameras(v,j.c,out)
    j.track = out/"texture"/(v.name+".npz")
    j.texture = image.texture(j.g,j.start,j.track)
    j.lens = texture_prior(j.texture)
    j.p1 = float(image.estimate(*j.texture,[0])[0])
    return j


def candidate(job,out,theta,cfg,mode):
    folder = out/"solution"/mode
    require(folder.resolve()==folder,"invalid sweep camera folder")
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(job.v.name+".npz")
    trace = path.with_suffix(".json")
    recipe = base.motion.local.source_key(material,texture_prior,calibration,equations,bounded,solve,prepare,
                                           image.altered,image.design,image.pair_design,image.remove_pairs,
                                           image.estimate,image.selected_pairs,image.texture)
    key = dict(code=recipe,parent=digest(out.parent/"panel_height"/"summary.json"),
               texture=digest(job.track),mode=mode,spec=cfg,scale=image.SCALES.tolist(),
               slots=image.SLOTS.tolist(),geometry=theta.tolist())
    if trace.exists():
        record = read(trace)
        require(record["key"]==key and record["camera"]==digest(path),"different sweep solution")
        cam = height.source.restore(path,job)
        steps = record["steps"]
    else:
        cam,steps = solve(job,theta,cfg,mode)
        base.rig_report(job,cam,mode)
        base.save_candidate(job,out,cam,mode)
        save_json(trace,dict(key=key,camera=digest(path),steps=steps))
    print(job.v.name,mode,"p1, ms",round(cam.rig[35],5),round(cam.rig[37]*1000.,3),flush=True)
    return cam,steps,[trace,path]


def execute(views,root,out,workers,cfg):
    parent = out.parent/"panel_height"
    spec = read(root/"ptz_panel_height.json")
    ctx = base.context(root,out,read(root/"ptz_panel_depth.json"))
    data = height.obs.evidence([],parent,ctx.plan,workers)
    theta = np.array(read(parent/"solution"/"surveyed"/"fit.json")["solution"][:height.N])
    load = base.motion.base.corners.read_rows
    prior = {r["name"]:r for r in load(parent/"clock.csv")}
    by = {v.name:v for v in views}
    active = {v.name for v in height.selected(views,data,spec)}
    focus = spec["stripe"]["shot"]
    names = list(cfg["windows"])
    require(focus in names and set(names)<=active and prior.keys()==by.keys(),"missing survey cameras")
    require(all(int(r["active"])==int(n in active) for n,r in prior.items()),"changed survey group")
    files = image.collect(views,out,spec["stripe"],workers)
    (out/"texture").mkdir(exist_ok=True)
    for name in names:
        files.append(image.track(by[name],out,cfg["windows"][name],cfg))
    files.extend([out/p for p in ("stripe.npz","identities.csv","source.npz")])
    steps,rigs,motion,pairs,optics = [],[],[],[],[]
    cameras = {}
    with ThreadPoolExecutor(workers) as pool:
        jobs = dict(zip(names,pool.map(lambda n:prepare(by[n],out,ctx,spec,NS(data=data)),names)))
        def trial(job):
            models = {"surveyed":(theta,job.start)}
            traces,paths = [],[]
            for mode in MODES[1:]:
                cam,history,output = candidate(job,out,theta,cfg,mode)
                models[mode] = (theta,cam)
                traces.extend(history)
                paths.extend(output)
            controls = []
            for mode,(_,cam) in models.items():
                control = base.rig_report(job,cam,mode)
                control.update(actual_p1=cam.rig[35],actual_p2=cam.rig[36],
                               limit=int(np.any(np.isclose(cfg["readout_ms"],cam.rig[37]*1000.))))
                controls.append(control)
            common = jobs[focus].p1 if job.v.mount==jobs[focus].v.mount else 0.
            checks,matched,estimates,job.extra = image.motion_checks(job,models,common)
            return models,traces,paths,controls,checks,matched,estimates

        for name,result in zip(names,pool.map(trial,jobs.values())):
            cameras[name],traces,paths,controls,checks,matched,estimates = result
            for dest,rows in zip((steps,files,rigs,motion,pairs,optics),
                                 (traces,paths,controls,checks,matched,estimates)):
                dest.extend(rows)
        def review(v):
            return image.replay(v,out,jobs.get(v.name),cameras.get(v.name),ctx,spec,cfg,data,
                                prior[v.name],theta,MODES)

        print("replay sweep",len(views),flush=True)
        tested = list(pool.map(review,views))
    metrics = list(height.obs.metrics(tested,MODES))
    detail = next(d for _,_,d in tested if d.focus is not None)
    totals = image.verify(tested,metrics,parent,detail.fixed)
    availability = load(out/"availability.csv")
    require(totals["grid"]==sum(int(r["valid"]) for r in availability),"changed sweep support")
    totals.update(decoded=sum(int(r["decoded"]) for r in availability),
                  stripe_frames=sum(int(r["frames"]) for r in availability),
                  programmes_with_stripe=len({r["pg"] for r in availability if int(r["valid"])}),
                  fit_rows=sum(len(b.j) for j in jobs.values() for b in j.data),
                  fit_native=sum(len(j.obs.j) for j in jobs.values() if j.obs is not None))
    profiles = [d.profile for _,_,d in tested if d.profile is not None]
    contrast,predicted = image.profile_model(profiles,cfg,detail.focus)
    tables = dict(clock=[r for r,_,_ in tested],metrics=metrics,rig=rigs,history=steps,motion=motion,
                  pairs=pairs,optics=optics,fixed=detail.fixed,contrast=contrast,predicted=predicted)
    for key,rows in tables.items():
        p = out/(key+".csv")
        csv_file(p,rows)
        files.append(p)
    return dict(totals=totals,modes=MODES,registered=False,geometry=theta.tolist()),files


def run(args):
    cv2.setNumThreads(1)
    height.run(args)
    views,ref = base.motion.local.view_pool(args)
    root = args.spec.resolve().parent
    spec = root/"ptz_panel_sweep.json"
    cfg = read(spec)
    require(cfg["schema"]=="rinkspace.ptz-panel-sweep/1","different sweep config")
    out = (ref/"opening_joint"/"separation").resolve()/"panel_sweep"
    require(all(p.resolve()==p for p in (out,out/"texture",out/"solution")),"invalid sweep destination")
    out.mkdir(exist_ok=True)
    key = dict(parent=digest(out.parent/"panel_height"/"summary.json"),session=digest(Path(__file__)),
               review=digest(Path(image.__file__)),spec=digest(spec))
    receipt = out/"summary.json"
    if receipt.exists():
        report = read(receipt)
        require(report["key"]==key and all(digest(out/k)==h for k,h in report["hashes"].items()),
                "changed sweep evidence")
    else:
        report,files = execute(views,root,out,args.workers,cfg)
        save_json(receipt,dict(key=key,hashes={p.relative_to(out).as_posix():digest(p) for p in files},**report))
    print("optical sweep",report["totals"],flush=True)
    return 0
