"""Cross-check nonuniform motion against native pixels and the implicit exposure time."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from . import ptz_line_native as native, ptz_panel_sweep as sweep
from .ptz_audit import save_json
from .ptz_inputs import digest, read, require
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_curve_repair as curve, ptz_panel_sweep as fit

base = fit.base
local = base.motion.local


def pack(z):
    """Preserve all original float32 endpoints and forward/backward flags, including failures."""
    require(z.shape[1]==9 and np.isin(z[:,5:],(0.,1.)).all(),"unexpected native match")
    p = z[:,:5].astype(np.float32)
    require(np.array_equal(p,z[:,:5],equal_nan=True),"changed native precision")
    return p,np.packbits(z[:,5:].astype(np.uint8),axis=1).ravel()


def neighbourhood(flag):
    """Include both endpoints of each comparison and up to four intervals on either side."""
    candidate = np.flatnonzero(flag)
    around = np.unique(np.clip(candidate[:,None]+np.arange(-4,5),0,len(flag)-1))
    return around,np.union1d(around,around+1)


def sample(v,c,path,flag,stamp):
    wanted,ids = neighbourhood(flag)
    if not path.exists():
        velocity = np.zeros((len(flag),6))
        velocity[:,:4] = np.nan
        chunks,seen,offsets = [],[],[0]
        valid = np.zeros(len(flag),bool)
        prev = None
        for j,im,hide in local.native(v,c,ids):
            if j-1 in wanted:
                require(prev is not None and prev[0]==j-1,"nonconsecutive motion probe")
                seen.append(j-1)
                if hide is not None and prev[2] is not None:
                    velocity[j-1],match = native.raw_step(prev[1],im,prev[2],hide)
                    chunks.append(match)
                    valid[j-1] = True
                    offsets.append(offsets[-1]+len(match))
                else:
                    offsets.append(offsets[-1])
            prev = j,im.copy(),hide
        require(np.array_equal(seen,wanted),"lost motion probe")
        values,flags = pack(np.vstack(chunks) if chunks else np.empty((0,9)))
        base.house.save(path,source=v.w["source_sha256"],mask=v.w["mask_sha256"],camera=v.camera_sha,
                        stamp=stamp,pts=c.pts,tb=v.w["tb"],checked=wanted,velocity=velocity,valid=valid,
                        offsets=offsets,points=values,flags=flags)
    z = arrays(path)
    require(str(z["stamp"])==stamp and str(z["camera"])==v.camera_sha and
            str(z["source"])==v.w["source_sha256"] and str(z["mask"])==v.w["mask_sha256"] and
            np.array_equal(z["tb"],v.w["tb"]) and np.array_equal(z["pts"],c.pts) and
            np.array_equal(z["checked"],wanted) and z["offsets"][-1]==len(z["points"])==len(z["flags"]),
            ("different step evidence",v.name))
    return z


def state(stride,possible,valid,velocity,ref,confirmed):
    if stride>1.1:
        return "pts_gap"
    if not possible:
        return "ordinary"
    if not valid:
        return "masked"
    if velocity[4]<20 or velocity[5]<3 or not np.isfinite(ref).all():
        return "insufficient"
    return "supported" if confirmed else "unconfirmed"


def measure(v,out,stamp):
    g,c,_,b = base.panel.setup(v,out.parent)
    n = len(c.pts)-1
    period = v.w["step"]*v.w["tb"][0]/v.w["tb"][1]
    stride = np.diff(c.pts)/v.w["step"]
    local_stride = np.diff(c.time)/period
    changed = ~np.isclose(local_stride,stride)
    possible,_,amount,speed = curve.departures(c,source_stride=stride)
    flagged = possible|(stride>1.1)|changed
    path = out/(v.name+".npz") if flagged.any() else None
    measured = []
    labels = np.full(n,"ordinary",dtype=object)
    if path is not None:
        # A complete prior scan is also usable. Select the same neighbourhood on every replay.
        wanted,_ = neighbourhood(flagged)
        full = path.exists() and len(arrays(path)["checked"])==n
        z = sample(v,c,path,np.ones(n,bool) if full else flagged,stamp)
        a = z["velocity"]
        a[~np.isin(np.arange(n),wanted),4:] = 0.
        observed,ref,scatter = native.step_support(a,stride)
        ok,_,ratio = curve.cadence(c,dict(velocity=a,observed=observed,possible=possible,ref=ref),
                                 source_stride=stride)
        for j in np.flatnonzero(flagged):
            labels[j] = state(stride[j],possible[j],z["valid"][j],a[j],ref[j],ok[j])
            if changed[j] and labels[j]=="ordinary":
                labels[j] = "adjusted_only"
            measured.append(dict(name=v.name,pg=v.pg,mount=v.mount,frame=int(j),
                pts=int(c.pts[j]),next_pts=int(c.pts[j+1]),stride=stride[j],local_stride=local_stride[j],
                status=labels[j],prior_adjustment=int(changed[j]),
                camera_change=amount[j],camera_speed=speed[j],matches=int(a[j,4]),cells=int(a[j,5]),
                dx=a[j,0],dy=a[j,1],ref_dx=ref[j,0],ref_dy=ref[j,1],scatter=scatter[j],ratio=ratio[j]))
    # A one-millisecond perturbation at fixed controls, including implicit row-time feedback.
    probe = sweep.altered(c,np.r_[np.zeros(4),.001])
    guard = base.motion_guard(NS(c=c,g=g,clock=b),probe)
    for row in measured:
        row["step_1ms"],row["bend_1ms"] = guard[row["frame"]]
    info = dict(name=v.name,pg=v.pg,mount=v.mount,frames=len(c.pts),intervals=n,screened=int(flagged.sum()),
                gaps=int((labels=="pts_gap").sum()),supported=int((labels=="supported").sum()),
                checked=len(wanted) if path is not None else 0,
                adjusted=int(changed.sum()),knot_ms=1000.*c.dt,exposure_ms=1000.*period)
    return info,measured,labels,guard,path


def refit(v,mode,out,ctx,spec,cfg,data,theta,old,p1):
    """Run the same continuous solve with one non-negotiable optical condition."""
    j = fit.prepare(v,out,ctx,spec,NS(data=data))
    if mode=="absolute_p1":
        j.p1 = p1-j.c.rig[35]
        cam,steps = fit.solve(j,theta,cfg,"texture")
    else:
        ms = j.c.rig[37]*1000.
        cam,steps = fit.solve(j,theta,dict(cfg,readout_ms=[ms,ms]),"combined")
    control = base.rig_report(j,cam,mode)
    control.update(actual_p1=cam.rig[35])
    base.save_candidate(j,out,cam,mode)
    models = dict(surveyed=(theta,j.start))
    models[mode] = (theta,cam)
    t,p,_,_ = j.texture
    a,b = t[:,:2].astype(int).T
    groups = sweep.pair_design(t,p)
    slopes = []
    for _,lens in models.values():
        uv,ok,_ = sweep.transfer(j.g,lens,a,b,t[:,2:4])
        require(ok.all(),"lost comparison matches")
        err = t[:,5]-uv[:,1]
        slopes.append([sweep.drift(t[ix,2],err[ix]) for ix in
                       (groups.ix==k for k in range(len(groups.count)))])
    j.extra = dict(texture_slope=np.array(slopes).T)
    result = sweep.replay(v,out,j,models,ctx,spec,cfg,data,old,theta,tuple(models))
    return result,control,[dict(row,mode=mode) for row in steps]


def controls(views,out,root,pool):
    """The common absolute coefficient and the per-shot locked timing have different populations."""
    cfg = read(root/"ptz_panel_sweep.json")
    spec = read(root/"ptz_panel_height.json")
    focus = spec["stripe"]["shot"]
    p1 = arrays(out/"solution"/"texture"/(focus+".npz"))["rig"][35]
    parent = out.parent/"panel_height"
    survey = read(out/"summary.json")
    theta = np.array(survey["geometry"])
    load = base.motion.base.corners.read_rows
    prior = {r["name"]:r for r in load(parent/"clock.csv")}
    ref = {(r["group"],r["target"]):r for r in load(out/"metrics.csv")}
    by = {v.name:v for v in views}
    paths = []
    for mode in ("absolute_p1","fixed_readout"):
        names = [n for n in cfg["windows"] if mode=="fixed_readout" or by[n].mount==by[focus].mount]
        folder = out/"solution"/mode
        require(folder.resolve()==folder,"invalid control folder")
        folder.mkdir(exist_ok=True)
        path = folder/"summary.json"
        if not path.exists():
            ctx = base.context(root,out,read(root/"ptz_panel_depth.json"))
            data = fit.height.obs.evidence([],parent,ctx.plan,1)
            trials = list(pool.map(lambda n:refit(by[n],mode,out,ctx,spec,cfg,data,theta,prior[n],p1),names))
            results = [r for r,_,_ in trials]
            tables = dict(metrics=list(fit.height.obs.metrics(results,("surveyed",mode))),
                          rig=[c for _,c,_ in trials],clock=[r for r,_,_ in results],
                          history=[s for _,_,steps in trials for s in steps])
            if mode=="fixed_readout":
                tables["fixed"] = next(d.fixed for _,_,d in results if d.fixed)
            files = [folder/(n+".npz") for n in names]
            for k,table in tables.items():
                f = folder/(k+".csv")
                csv_file(f,table)
                files.append(f)
            require(all(digest(out/k)==h for k,h in survey["hashes"].items()),"changed survey")
            save_json(path,dict(parent=digest(out/"summary.json"),condition=mode,
                                hashes={p.name:digest(p) for p in files},registered=False))
        log = read(path)
        require(log["parent"]==digest(out/"summary.json") and not log["registered"] and
                all(digest(folder/k)==h for k,h in log["hashes"].items()),"different control inputs")
        require([r["name"] for r in load(folder/"clock.csv")]==names,"control coverage")
        for n in names:
            c = by[n].camera()
            trial = fit.height.source.restore(folder/(n+".npz"),NS(c=c,v=by[n]))
            if mode=="fixed_readout":
                require(abs(trial.rig[37]-c.rig[37])<1.e-12,"changed readout")
            else:
                r = c.rig.copy()
                r[35] = p1
                require(np.allclose(r,trial.rig,rtol=0,atol=1.e-12),"changed absolute coefficient")
        for r in load(folder/"metrics.csv"):
            if r["group"] in names:
                baseline = ref[r["group"],r["target"]]
                require(int(r["n"])==int(baseline["n"]) and
                        abs(float(r["surveyed_p95"])-float(baseline["surveyed_p95"]))<1.e-5,
                        "different control samples")
        paths.append(path)
    return paths


def sensitivity(records):
    bins = {}
    for _,measured,labels,guard,_ in records:
        kinds = labels.copy()
        for j in np.flatnonzero(labels=="supported"):
            span = np.arange(max(0,j-1),min(j+2,len(labels)))
            kinds[span[labels[span]=="ordinary"]] = "adjacent"
        for row in measured:
            j = row["frame"]
            vicinity = guard[max(0,j-1):j+2]
            row["local_step_1ms"],row["local_bend_1ms"] = vicinity.max(0)
        for k in np.unique(kinds):
            bins.setdefault(k,[]).append(guard[kinds==k])
    for key,blocks in sorted(bins.items()):
        a = np.vstack(blocks)
        yield base.score(dict(status=key),a,("step_1ms","bend_1ms"))


def run(args):
    fit.run(args)
    views,ref = local.view_pool(args)
    parent = (ref/"opening_joint"/"separation").resolve()/"panel_sweep"
    out = parent/"steps"
    require(out.resolve()==out,"invalid motion output path")
    out.mkdir(exist_ok=True)
    stamp = local.source_key(pack,neighbourhood,sample,native.raw_step,local.native,local.edges.occlusions)
    key = dict(sweep=digest(parent/"summary.json"),review=digest(Path(__file__)),sampling=stamp,
               motion=local.source_key(curve.departures,curve.cadence,native.step_support,base.motion_guard))
    path = out/"summary.json"
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        ctrl = controls(views,parent,args.spec.resolve().parent,pool)
        key["controls"] = [digest(p) for p in ctrl]
        if path.exists():
            result = read(path)
            require(result["key"]==key and all(digest(out/k)==h for k,h in result["hashes"].items()),
                    "changed step audit")
        else:
            records = list(pool.map(lambda v:measure(v,out,stamp),views))
            groups = list(sensitivity(records))
            shots = [r[0] for r in records]
            steps = [s for r in records for s in r[1]]
            files = [r[-1] for r in records if r[-1] is not None]
            for name,table in (("shots",shots),("steps",steps),("sensitivity",groups)):
                f = out/(name+".csv")
                csv_file(f,table)
                files.append(f)
            totals = {k:sum(r[k] for r in shots) for k in
                      ("frames","intervals","screened","gaps","supported","checked","adjusted")}
            totals.update(programmes=len({r["pg"] for r in shots}),shots=len(shots),
                          supported_prior=sum(r["prior_adjustment"] for r in steps if r["status"]=="supported"))
            old = read(parent/"summary.json")["totals"]
            require(all(totals[k]==old[k] for k in ("frames","shots","programmes")) and
                    totals["intervals"]==old["middle"]==sum(g["n"] for g in groups) and
                    totals["screened"]==len(steps),"lost motion intervals")
            result = dict(key=key,totals=totals,hashes={p.name:digest(p) for p in files},registered=False)
            save_json(path,result)
    print("native motion steps",result["totals"],flush=True)
    return 0
