"""Condition optical and physical camera parameters on the retained exposure clock."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy import sparse

from . import ptz_exposure_clock as clock
from ..review import ptz_lens_depth as audit
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_report import csv_file
from ..review.ptz_audit import save_json
from ..review.ptz_replay import arrays

base, height, fit, image = clock.base, clock.height, clock.fit, clock.image
review, obs = clock.review, clock.obs


def columns(job, cam, theta):
    """Equivalent ray observations for the six fixed-column edges at the current iterate.

    The derivative is dy - slope * dx. Regenerate the intersection on every step,
    and evaluate the exact nonlinear column objective in the line search.
    """
    data = job.obs
    xyz = np.empty((len(data.j), 3))
    n = np.ones((len(data.j), 2))
    for edge in np.unique(data.edge):
        ii = data.edge == edge
        t = data.u[ii].copy()
        def world(u):
            return height.edge_xyz(job.chart, edge, u, theta)
        for _ in range(7):
            q = world(t)
            p = cam.project(job.g.core, data.j[ii], q, jac=True)
            tangent = (world(t+1.e-6)-world(t-1.e-6))/.000002
            d = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
            dx = data.x[ii]-p["uv"][:, 0]
            require(not p["status"].any() and (d[:, 0]>5.).all(), "invalid native column ray")
            if abs(dx).max()<1.e-6:
                break
            t += np.clip(dx/d[:, 0], -.05, .05)
        require(abs(dx).max()<.001 and (edge not in (2, 3) or ((t>=0.) & (t<=1.)).all()),
                "native intersection left edge")
        n[ii, 0] = -d[:, 1]/d[:, 0]
        xyz[ii] = q
    r = NS(g=job.g, j=data.j, uv=np.c_[data.x,data.y], xyz=xyz, n=n)
    return r, data.op, np.zeros(len(data.weight)), 1./data.weight, "native"


def prior(job, params, sigma_cm):
    """Express the existing texture likelihood in the rig solver's native units."""
    a, b = fit.calibration(job, "combined", params)
    M = np.eye(base.N)[fit.OPTICS]/fit.UNITS[:,None]
    h = M.T@a@M
    h[3,3] += 1./sigma_cm**2
    return h, M.T@b


def step(h, b, free):
    free = list(free)
    require(len(free)==len(set(free)) and set(free)<=set(fit.OPTICS[:-1]+[3]), "unsupported degree of freedom")
    d = np.zeros(len(b))
    if free:
        d[free] = np.linalg.solve(h[np.ix_(free,free)], b[free])
    return d


def solve(job, theta, params, sigma_cm, free, mode):
    """Profile all PTZ controls at fixed field, print installation and physical row interval."""
    require(np.array_equal(theta[:5],np.zeros(5)), "requires the registered surfaces")
    precision, trend = prior(job,params,sigma_cm)
    x, local = np.zeros(base.N), np.zeros(job.B.shape[1])
    history, pulls = [], []
    work = NS(**dict(vars(job), c=job.parent, anchor=job.anchor-sparse.eye(len(local),format="csr")*.01))

    def score(d, l):
        c = base.moved(job.parent,job.m,d,job.B,np.zeros_like(l))
        j = NS(**dict(vars(job),parent=c))
        return height.normal(j,l,0.,theta,False)+.5*d@precision@d-trend@d

    cost = score(x,local)
    for iteration in range(params["iterations"]):
        cam = base.moved(job.parent,job.m,x,job.B,local)
        if job.obs is not None:
            work.aux = job.aux+[columns(job,cam,theta)]
        parts = height.rig.linearize(work,x,local,"physical",detail=iteration==0)
        h,b,s = parts[:3]
        if iteration==0:
            for key,v in dict(parts[3],texture=trend).items():
                pulls.append(dict(name=job.v.name,mode=mode,material=key,**dict(zip(base.PARAMS,v))))
        dx = step(h+precision,b+trend-precision@x,free)
        dl = s@np.r_[1.,dx]
        for scale in (1.,.5,.25,.125,.0625,.03125,0.):
            d,l = x+scale*dx,local+scale*dl
            value = score(d,l)
            if value<=cost:
                break
        require(np.isfinite(value) and value<=cost,"non-descending physical step")
        history.append(dict(name=job.v.name,mode=mode,iteration=iteration+1,before=cost,after=value,
                            scale=scale,**dict(zip(base.PARAMS,d))))
        x,local,cost = d,l,value
        if not scale:
            break
    result = base.moved(job.parent,job.m,x,job.B,local)
    require(result.rig[37]==job.parent.rig[37],"changed row clock")
    return result,history,pulls


def candidate(job, out, mode, theta, params, sigma_cm, free, evidence):
    name = job.v.name
    folder = out/"solution"/mode
    folder.mkdir(parents=True,exist_ok=True)
    stamp = str((review.local.source_key(columns,prior,step,solve,height.rig.linearize,clock.guarded,
                                          fit.calibration,clock.prepare,height.normal),
                 digest(out.parent/"exposure_clock"/"summary.json"), mode, free, theta.tolist(),
                 params, sigma_cm, evidence))
    receipt = folder/(name+".json")
    path = folder/(name+".npz")
    if receipt.exists() and read(receipt)["stamp"]==stamp:
        record = read(receipt)
    else:
        result, history, pulls = solve(job,theta,params,sigma_cm,free,mode)
        clock.store_camera(job.v,out,mode,result,stamp)
        record = dict(stamp=stamp,history=history,pulls=pulls,sha256=digest(path))
        save_json(receipt,record)
    require(record["sha256"]==digest(path),"changed depth solution")
    cam = clock.restore(job.v,path,stamp)
    require(np.array_equal(cam.time,job.parent.time), "changed sensor clock")
    print(name,mode,round(record["history"][-1]["after"],3),flush=True)
    return cam,record


def degrees(mode):
    return dict(flex=fit.OPTICS[:-1], pin=fit.OPTICS[1:-1], pivot=[3,*fit.OPTICS[1:-1]],
                fixed=[], ink=[])[mode]


def taper(cam, centre, half):
    """Three overlapping smooth lobes in PTZ control space with compact temporal support."""
    u = (cam.first+np.arange(len(cam.ctrl))*cam.dt-centre)/(half*cam.dt)
    z = (u[:,None]-np.array([-.8,0.,.8]))/1.6
    lobes = np.maximum(0.,1.-z*z)**3
    f = np.exp(cam.ctrl[:,2])
    scale = sparse.diags(np.c_[1./f,1./f,np.full(len(f),1./960.)].ravel())
    return (scale@sparse.kron(lobes,sparse.eye(3),format="csr")).tocsr()


def upper_tail(x, width=.2):
    """Differentiable absolute P95 of readings with a finite transition width."""
    from scipy.optimize import brentq
    from scipy.special import expit
    a = np.abs(x)
    q = brentq(lambda u: expit((a-u)/width).mean()-.05, -10.*width, a.max()+10.*width)
    p = expit((a-q)/width)
    w = p*(1.-p)
    return q, np.sign(x)*w/w.sum()


def balance(job, parent, theta, config, strength):
    """Protect the upper tails of material groups when repairing a verified local jump.

    All touched rows, including the spline halo, remain in the nonlinear objective.
    The one-sided pressure acts on the smooth P95 of each group's errors.
    """
    from scipy.optimize import minimize

    v = job.v
    j, = np.flatnonzero(parent.pts==config["pts"])
    half = config["half_frames"]
    B = taper(parent,.5*(parent.time[j]+parent.time[j+1]),half)
    active = np.flatnonzero(np.asarray(abs(B).sum(1)).ravel()).reshape(-1,3)[:,0]//3
    lo,hi = parent.first+parent.dt*np.array([active[0]-2,active[-1]+2])
    take = (parent.time>=lo-abs(parent.rig[37])*.5)&(parent.time<=hi+abs(parent.rig[37])*.5)
    blocks = []
    for row in job.data:
        if not take[row.j].any():
            continue
        part = height.source.subset(row,take[row.j])
        part.partitions = height.tagged(row.partitions.ch,part,row.name)
        blocks.append(part)
    # Keep all relative, contour and section factors, even when a pair crosses this window.
    anchor = clock.penalty(parent,B,v.settings["motion_px"],1.)
    work = NS(**dict(vars(job),parent=parent,B=B,anchor=anchor,blocks=blocks))
    groups = []
    for row in blocks:
        if row.name not in ("current","archive"):
            continue
        mask = (abs(row.j-j-.5)<=half-.5)&~row.fixed&(row.weight>0.)
        start = np.sum(row.n*(row.uv-row.start),axis=1)
        labels = np.array([p["label"] for p in row.g.paths.values()])[row.pid]
        for group in np.unique(row.group[mask]):
            scope = mask&(row.group==group)
            masks = [scope]
            if group==1:
                masks.extend(scope&(labels==k) for k in np.unique(labels[scope]))
            for ok in masks:
                if ok.sum()>=16:
                    groups.append((row,ok,upper_tail(start[ok])[0]))
    require(groups,"no materials to protect")
    history = []
    x = np.zeros(B.shape[1])
    for it in range(3):
        cam = height.camera(work,x,0.)
        ref = []
        for row,ok,before in groups:
            y,a,_ = height.adjusted(work,row,cam,theta,True)
            idx = np.flatnonzero(ok)
            ref.append((y[idx],a[idx].toarray(),before))

        def tails(z,linear):
            value = 0.
            grad = np.zeros_like(z)
            for (y,A,before),(r,mask,_) in zip(ref,groups):
                diff = y-A@z if linear else height.adjusted(work,r,height.camera(work,x+z,0.),
                                                            theta,False)[0][np.flatnonzero(mask)]
                q, slope = upper_tail(diff)
                change = q-before
                if change>0.:
                    value += .5*strength*change**2
                    grad -= strength*change*(slope@A)
            return value,grad

        cost = height.normal(work,x,0.,theta,False)+tails(x*0.,True)[0]
        def loss(z):
            extra,grad = tails(z,True)
            return .5*z@K@z-b@z+extra,K@z-b+grad

        K,b = local_system(work,cam,theta,x)
        result = minimize(loss,x*0.,jac=True,method="BFGS")
        require(np.isfinite(result.x).all(),"invalid tail solution")
        for scale in (1.,.5,.25,.125,.0625,0.):
            z = scale*result.x
            value = height.normal(work,x+z,0.,theta,False)+tails(z,False)[0]
            if value<=cost+1.e-7:
                break
        require(value<=cost+1.e-7,"invalid balance step")
        history.append(dict(name=v.name,mode="balance",iteration=it+1,before=cost,after=value,scale=scale))
        x += z
        if not scale:
            break
    return height.camera(work,x,0.),history


def local_system(job,cam,theta,x):
    """Small dense PTZ normal matrix for compact corrections on the full material objective."""
    K = job.anchor.toarray()
    b = -K@x

    def add(y,a,w,radius):
        w = w if radius is None else w**2/np.hypot(1.,w*y/radius)
        A = a.toarray()
        M = A.T*w
        K[:] += M@A
        b[:] += M@y

    for r in job.blocks:
        y,a,_ = height.adjusted(job,r,cam,theta,True)
        add(y,a,np.r_[r.weight,r.weight[r.fixed]],3.)
    for r,op,observed,sigma,_ in job.aux:
        y,a,_ = height.adjusted(job,r,cam,theta,True)
        add(observed+op@y,op@a,1./sigma,2.)
    for r in job.contours:
        uv,a,_ = height.rig.projections(job,cam,r.j,r.xyz)
        add(r.obs-r.matrix@(uv-r.ref).ravel(),r.matrix@a,r.weight,None)
    if job.obs is not None:
        y,a,_ = height.native(job,cam,theta,True)
        op = job.obs.op
        add(op@y,op@a,job.obs.weight,2.)
    return K,b


def adjusted_print(job,z):
    """Use the same observations, reducing precision only where search support was insufficient."""
    r = next(r for r in job.data if r.name=="archive")
    idx = r.partitions.p[z.local]
    require(np.array_equal(r.uv[idx],z.d["uv"]) and np.array_equal(r.j[idx],z.j)
            and np.all(z.factor[z.protected|z.revised|r.fixed[idx]]==1.),"unsafe ink reweight")
    w = r.weight.copy()
    w[idx] *= z.factor
    require((w[idx]>0.).all() and len(np.unique(idx))==len(idx),"lost ink vote")
    trial = NS(**dict(vars(r),weight=w))
    data = [trial if part is r else part for part in job.data]
    # ready() divides each source into contiguous blocks. Retain the same partition addresses.
    blocks = []
    offset = 0
    for part in job.blocks:
        if part.name==r.name:
            take = slice(offset,offset+len(part.j))
            require(np.array_equal(part.uv,r.uv[take]),"different ink block")
            part = NS(**dict(vars(part),weight=w[take]))
            offset += len(part.j)
        blocks.append(part)
    require(offset==len(w),"missing archive block")
    return NS(**dict(vars(job),data=data,blocks=blocks))


def print_step(job,trial,z,ctx,limit):
    """Line search on the same spline, protecting both direct evidence and the original archive."""
    parent = job.parent
    require(np.array_equal(parent.rig,trial.rig) and np.array_equal(parent.time,trial.time)
            and np.array_equal(parent.pts,trial.pts),"incompatible print trial")
    scales = [0.,1.,.5,.25,.125,.0625]
    cams = {s:replace(parent,ctrl=parent.ctrl+s*(trial.ctrl-parent.ctrl)) for s in scales}
    samples = []
    for name,gf,a,st in base.house.packets(job.v,job.g,job.c):
        ii = base.panel.select(gf,a,ctx.plan["instance"])
        if len(ii):
            sub = base.panel.base.depth.subset(a,ii)
            samples.append((name,base.sample(gf,job.c,sub,st[ii],name,job.m,job.v.settings["house"])))
    measures = {name:base.residuals(r,list(cams.values())) for name,r in samples}
    groups = {}
    for r in job.data:
        if r.name not in ("archive","current","recovered"):
            continue
        ii = r.partitions.p
        qr = np.array([k.endswith("."+ctx.plan["frame"].split(".")[-1]) for k in r.g.keys])[r.pid[ii]]
        values = base.residuals(height.source.subset(r,ii),list(cams.values()))
        groups.setdefault("fit_"+r.name,[]).append(values)
        if qr.any():
            groups.setdefault("qr_"+r.name,[]).append(values[qr])
    measures.update({k:np.vstack(v) for k,v in groups.items()})
    measures.update({k:y for k,y in audit.ink_metrics(job,z,cams,ctx.plan).items()
                     if k.endswith("_current") or k in ("ink_rebound","ink_repeated")})
    scores = {k:np.percentile(abs(y),95,axis=0) for k,y in measures.items()}
    log = []
    for i,s in enumerate(scales):
        worse = [k for k,v in scores.items() if v[i]-v[0]>limit]
        gains = all(scores[k][i]<scores[k][0] for k in ("qr_recovered","qr_current","ink_rebound"))
        log.append(dict(scale=s,accepted=int(not worse and gains),blocked=",".join(worse),
                        **{k:v[i] for k,v in scores.items()}))
    chosen = next((r["scale"] for r in log if r["accepted"]),0.)
    return cams[chosen],chosen,log


def cached_camera(v,folder,mode):
    path = folder/"solution"/mode/(v.name+".npz")
    return clock.restore(v,path,str(arrays(path)["stamp"]))


def ledger_for(views,folder,workers):
    prior = folder/"exposure_clock"
    ledger = clock.evidence(views,prior,folder/"panel_sweep"/"steps",workers)
    for v in views:
        m = ledger[v.name]
        if review.cut_probes(v,prior,m):
            m.timed = clock.retime(m.start,m.delta,m.period,m.change)
        m.local = cached_camera(v,prior,"local") if m.change.any() else v.camera()
        require(np.array_equal(m.local.time,m.timed.time),"changed local exposure times")
    return ledger


MODES = ("working","previous","local","flex","restricted","alternative","proposal")


def trials(views,ledger,out,ctx,spec,data,params,cfg,workers):
    parent = out.parent/"exposure_clock"
    theta = np.array(spec["reference_mm"],float)
    joint = params["joint"]
    names = params["shots"]
    wall,printed = cfg["wall"]["shot"],cfg["print"]["shot"]
    lookup = {v.name:v for v in views}
    require(wall!=printed and {wall,printed}<=set(names) and set(names)<=lookup.keys(),
            "missing depth/print camera")
    def prepare(name):
        return clock.prepare(lookup[name],ledger[name],out,ctx,spec,data,joint)

    with ThreadPoolExecutor(workers) as pool:
        jobs = dict(zip(names,pool.map(prepare,names)))
        measured = {k:clock.guarded(jobs[k],joint["track_precision"]) for k in (wall,printed)}
        models = {k:dict(working=j.c,local=j.parent) for k,j in measured.items()}
        signatures = {}
        checks = list(audit.attribution(measured[wall],cached_camera(lookup[wall],parent,"guarded")))
        section = audit.section(jobs[wall],cfg["wall"])
        z = audit.profiles(jobs[printed],ctx,out.parent)
        z.paired,z.factor = audit.reliability(z,ctx.config["contrast_sigma_px"])
        csv_file(out/"ink.csv",list(audit.ink_log(z)))
        ink = adjusted_print(measured[printed],z)
        tasks = [(wall,"flex","flex"),(wall,"restricted","pin"),(wall,"alternative","pivot"),
                 (printed,"flex","flex"),(printed,"restricted","fixed"),(printed,"alternative","ink")]

        def conditions(task):
            name,key,mode = task
            proof = digest(out/"ink.csv") if mode=="ink" else ""
            j = ink if mode=="ink" else measured[name]
            return candidate(j,out,mode,theta,joint,cfg["height_sigma_cm"],degrees(mode),proof)

        hist,pulls,rigs = [],[],[]
        for (name,key,mode),(cam,record) in zip(tasks,pool.map(conditions,tasks)):
            models[name][key] = cam
            hist.extend(record["history"])
            pulls.extend(record["pulls"])
            rigs.append(dict(name=name,key=key,fit=mode,height_mm=(cam.rig[17]-jobs[name].c.rig[17])*1000.*jobs[name].m,
                             **dict(zip(image.PARAMS,cam.rig[image.SLOTS]))))

    models[wall]["proposal"],tail = balance(measured[wall],jobs[wall].parent,theta,cfg["wall"],
                                            cfg["wall"]["tail_precision"])
    hist.extend(tail)
    models[printed]["proposal"],fraction,steps = print_step(jobs[printed],models[printed]["alternative"],z,
                                                           ctx,params["limits"]["material_px"])
    for name in models:
        j = jobs[name]
        signatures[name] = str((name,cfg,digest(parent/"summary.json"),digest(Path(__file__)),
                                digest(Path(audit.__file__)),digest(out/"ink.csv")))
        path = clock.store_camera(j.v,out,"proposal",models[name]["proposal"],signatures[name])
        models[name]["proposal"] = clock.restore(j.v,path,signatures[name])
    measured_rows = list(audit.depth(jobs[wall],section,models[wall]))
    tables = dict(history=hist,pulls=pulls,rig=rigs,attribution=checks,section=measured_rows,print_steps=steps)
    for k,rows in tables.items():
        csv_file(out/(k+".csv"),rows)
    print("print step",fraction,"finite-window uncertainty",int((z.factor<1.).sum()),flush=True)
    return jobs,models,z,tables


def assess(name,m,detail,checks,limits,wall,section):
    """Apply the preceding motion and material limits without changing their cutoffs."""
    def alias(rows):
        return [dict(row,**{"local_"+k[9:]:v for k,v in row.items() if k.startswith("proposal_")}) for row in rows]
    d = NS(motion=alias(detail.motion),windows=alias(detail.windows))
    decision = review.selection(name,m,d,limits)
    reasons = [r for r in decision["reason"].split(",") if r]
    tests = ["ice","rail","other_print","grid","source","texture_raw","texture_slope"]
    if not wall:
        tests.extend(("archive","fit_archive_print","fit_archive_qr","fit_recovered_qr",
                      "direct_qr_left_current","direct_qr_right_current","fit_current_print"))
    for key in tests:
        a = checks[key]
        old,new = np.percentile(abs(a[:,[MODES.index("previous"),MODES.index("proposal")]]),95,axis=0)
        if new-old>limits["material_px"]:
            reasons.append(key)
    if wall:
        pairs = [r for r in detail.cross if r["supported"] and r["pts"]<=wall["pts"]<r["next_pts"]]
        require(pairs,"missing cross-step measurements")
        if np.median([r["proposal"] for r in pairs])>=np.median([r["previous"] for r in pairs]):
            reasons.append("cross")
        for ring in wall["rings"]:
            sample = [r for r in section if r["target"]==ring and np.isfinite(r["working_gap"])]
            require(sample,"no same-column native gap")
            for metric in ("gap","ring","toe"):
                y = np.array([[r[k+"_"+metric] for k in ("working","proposal")] for r in sample])
                old,new = np.percentile(abs(y),95,axis=0)
                if new-old>limits["material_px"]:
                    reasons.append(ring+"_"+metric)
    decision.update(reason=",".join(reasons),action="proposal" if not reasons else "previous")
    return decision


def replay_all(views,ledger,out,ctx,spec,data,params,cfg,workers,jobs,models,z,tables):
    folder = out.parent
    load = base.motion.base.corners.read_rows
    prior = {r["name"]:r for r in load(folder/"panel_height"/"clock.csv")}
    old = {r["name"]:r for r in load(folder/"exposure_clock"/"selection.csv")}
    ref = np.array(spec["reference_mm"],float)
    def one(v):
        name = v.name
        m = ledger[name]
        c = v.camera()
        local = m.local if m.change.any() else c
        previous = local if old[name]["action"]=="local" else c
        cams = {k:previous for k in MODES}
        cams.update(working=c,local=local)
        cams.update(models.get(name,{}))
        trials = {k:(ref,cam) for k,cam in cams.items()}
        info,checks,d = review.replay(v,out,jobs.get(name),trials,m,ctx,spec,data,prior[name])
        decision = dict(name=name,prior=old[name]["action"],action="previous")
        if name in models:
            wall = cfg["wall"] if name==cfg["wall"]["shot"] else None
            if not wall:
                checks.update(audit.ink_metrics(jobs[name],z,cams,ctx.plan))
            decision.update(assess(name,m,d,checks,params["limits"],wall,tables["section"]))
        chosen = decision["action"]
        for key,y in checks.items():
            checks[key] = np.column_stack((y,y[:,MODES.index(chosen)]))
        for table in (d.cross,d.motion,d.windows):
            for r in table:
                r.update({"selected"+k[len(chosen):]:v for k,v in r.items()
                          if k==chosen or k.startswith(chosen+"_")})
        final = cams[chosen]
        limits = clock.curve.intervals(final)
        decision["between_max"] = float(limits["sampled"].max())
        decision["reverse_max"] = float(limits["reverse_bound"].max())
        d.selection = [decision]
        return info,checks,d
    order = sorted(views,key=lambda v:v.name not in jobs)
    with ThreadPoolExecutor(workers) as pool:
        tested = list(pool.map(one,order))
    metrics = list(obs.metrics(tested,(*MODES,"selected")))
    fixed = [r for _,_,d in tested for r in d.fixed]
    totals = review.verify(tested,metrics,out,fixed)
    previous = load(folder/"exposure_clock"/"metrics.csv")
    lookup = {(a["group"],a["target"]):a for a in metrics}
    for r in previous:
        row = lookup[r["group"],r["target"]]
        require(row["n"]==int(r["n"]) and all(abs(row["previous_"+k]-float(r["selected_"+k]))<1.e-5
                                             for k in ("median","p95")),("changed prior",r["group"],r["target"]))
    tables.update(metrics=metrics,clock=[r for r,_,_ in tested],fixed=fixed)
    for key in ("motion","windows","cross","selection"):
        tables[key] = [r for _,_,d in tested for r in getattr(d,key)]
    for key in ("selection","metrics","clock","motion","windows","fixed","cross"):
        csv_file(out/(key+".csv"),tables[key])
    totals.update(verified_previous=len(previous),ink=len(z.j),clipped=int(z.clipped.sum()),
                  softened=int((z.factor<1.).sum()),direct=int(np.isfinite(z.direct).sum()),
                  section=len(tables["section"]),events=len(tables["motion"]))
    return totals


def selected_camera(v,out):
    """Opt-in evaluation of a screened shot. Fall through to the earlier screened manifest."""
    proof = read(out/"summary.json")
    require(digest(out.parent/"exposure_clock"/"summary.json")==proof["key"]["parent"] and
            digest(out/"selection.csv")==proof["files"]["selection.csv"],"different depth trial")
    matches = [r for r in base.motion.base.corners.read_rows(out/"selection.csv") if r["name"]==v.name]
    require(len(matches)==1 and matches[0]["action"] in ("proposal","previous"),"unknown trial decision")
    if matches[0]["action"]=="previous":
        return clock.selected_camera(v,out.parent/"exposure_clock")
    key = "solution/proposal/"+v.name+".npz"
    require(digest(out/key)==proof["files"][key],"different proposal")
    return cached_camera(v,out,"proposal")


def execute(args,views,ref):
    root = args.spec.resolve().parent
    folder = (ref/"opening_joint"/"separation").resolve()
    parent = folder/"exposure_clock"
    out = folder/"lens_depth"
    require(all(p.resolve()==p for p in (out,out/"solution",out/"sections",parent)),"invalid experiment path")
    out.mkdir(exist_ok=True)
    spec = read(root/"ptz_panel_height.json")
    params = read(root/"ptz_exposure_clock.json")
    cfg = read(root/"ptz_lens_depth.json")
    require(cfg["schema"]=="rinkspace.ptz-lens-depth/1" and cfg["height_sigma_cm"]>0.
            and cfg["wall"]["tail_precision"]>0. and 0.<cfg["wall"]["seed_distance_px"]<100.,
            "invalid lens-depth configuration")
    key = dict(parent=digest(parent/"summary.json"),session=digest(Path(__file__)),
               review=digest(Path(audit.__file__)),config=cfg)
    receipt = out/"summary.json"
    result = read(receipt) if receipt.exists() else None
    if result and result["key"]==key:
        require(all(digest(out/k)==h for k,h in result["files"].items()),"changed lens-depth evidence")
    else:
        workers = args.workers
        ctx = base.context(root,out,read(root/"ptz_panel_depth.json"))
        data = obs.evidence([],folder/"panel_height",ctx.plan,workers)
        ledger = ledger_for(views,folder,workers)
        jobs,models,z,tables = trials(views,ledger,out,ctx,spec,data,params,cfg,workers)
        totals = replay_all(views,ledger,out,ctx,spec,data,params,cfg,workers,jobs,models,z,tables)
        preceding = read(parent/"summary.json")["totals"]
        require(totals["events"]==preceding["screened"] and totals["shots"]==len(tables["selection"]),
                "lost previous checks")
        picked = [r for r in tables["selection"] if r["action"]=="proposal"]
        files = survey_all(views,out,cfg["wall"],ctx.plan["instance"],picked,ledger,tables,totals,workers)
        totals.update(proposals=len(picked),selected=sum(r["action"]=="proposal" or r["prior"]=="local"
                                                        for r in tables["selection"]))
        files += [out/(k+".csv") for k in (*tables,"ink","identities")]
        files += [out/"stripe.npz",out/"source.npz"]
        files += list((out/"solution").glob("*/*.npz"))+list((out/"solution").glob("*/*.json"))
        result = dict(key=key,totals=totals,registered=False,geometry=spec["reference_mm"],decisions=picked,
                      files={p.relative_to(out).as_posix():digest(p) for p in files})
        save_json(receipt,result)
    print("lens depth",result["totals"],flush=True)
    return 0


def run(args):
    cv2.setNumThreads(1)
    clock.run(args)
    return execute(args,*review.local.view_pool(args))


def survey_shot(v,out,config,label,cam):
    import hashlib
    tr = obs.shape.tr
    code = review.local.source_key(audit.adjacent,audit.measure,audit.survey,obs.curve,
                                   tr.co_rails,tr.rails.detector,audit.support.verify)
    key = (v.camera_sha,v.w["field"],v.w["source_sha256"],v.w["tb"],label,config,code)
    h = hashlib.sha256(str(key).encode())
    for a in (cam.ctrl,cam.time,cam.pts,cam.rig):
        h.update(np.ascontiguousarray(a).tobytes())
    return audit.survey(v,out,config,label,cam,h.hexdigest())


def survey_all(views,out,config,label,picked,ledger,tables,totals,workers):
    """Use identical post-fit checks for every shot, including those with no matching stamps."""
    selected = {r["name"] for r in picked}
    previous = {r["name"]:r["prior"] for r in tables["selection"]}
    dest = out/"sections"
    dest.mkdir(exist_ok=True)
    def one(v):
        if v.name in selected:
            cam = cached_camera(v,out,"proposal")
        else:
            cam = ledger[v.name].local if previous[v.name]=="local" else v.camera()
        z = survey_shot(v,out,config,label,cam)
        return (*audit.summaries(v,z),list(audit.separation(v,z)))
    with ThreadPoolExecutor(workers) as pool:
        data = list(pool.map(one,views))
    coverage = [r for r,_,_ in data]
    rows = [r for _,items,_ in data for r in items]
    pairs = [r for _,_,items in data for r in items]
    require(len(coverage)==totals["shots"] and sum(r["accepted"] for r in coverage)==sum(r["n"] for r in rows),
            "incomplete common-column check")
    tables.update(coverage=coverage,depth=rows,arc_pairs=pairs)
    totals["depth_checks"] = {k:sum(r[k] for r in coverage) for k in
                              ("sliding","attempts","frames","accepted","paired_frames","paired_depth")}
    totals["depth_checks"].update(shots=len({r["name"] for r in rows}),programmes=len({r["pg"] for r in rows}))
    totals["depth_checks"]["outer_paired_frames"] = sum(r["frames"] for r in pairs
                                                         if r["dx_max"]==24. and r["target"]=="outer")
    csv_file(out/"arc_pairs.csv",pairs)
    csv_file(out/"coverage.csv",coverage)
    csv_file(out/"depth.csv",rows)
    return [dest/(r["name"]+".npz") for r in coverage if r["attempts"]]
