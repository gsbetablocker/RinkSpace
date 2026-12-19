"""Native displacement, exposure identity and material replay on a fixed source ledger."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import cv2
import numpy as np

from . import ptz_motion_steps as steps, ptz_panel_sweep as sweep, ptz_line_native as native
from .ptz_inputs import require, read
from .ptz_replay import arrays
from .ptz_report import csv_file
from ..session import ptz_curve_repair as curve

local = steps.local
base = steps.base


def screen_pair(left,right):
    """Unseeded broad search. Appearance includes the athlete, background tracking excludes them."""
    a,mask = left
    b,other = right
    diff = cv2.absdiff(a,b)
    support = diff[35:233,45:418]
    change = (cv2.mean(support)[0],cv2.countNonZero(cv2.threshold(support,5,1,cv2.THRESH_BINARY)[1]))
    empty = np.r_[change,np.full(4,np.nan),0.,0.]
    if mask is None or other is None:
        return empty
    p = cv2.goodFeaturesToTrack(a,144,.0006,9,mask=mask,blockSize=5)
    if p is None or len(p)<16:
        return empty
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(19,19),maxLevel=3)
    p,q = p[:,0],q[:,0]
    u,v = np.rint(q).astype(int).T
    keep = (ok[:,0]>0)&(u>=0)&(u<480)&(v>=0)&(v<270)
    keep &= other[v.clip(0,269),u.clip(0,479)]>0
    if keep.sum()<12:
        return empty
    affine,inlier = cv2.estimateAffinePartial2D(p[keep],q[keep],ransacReprojThreshold=1.15,maxIters=100)
    if affine is None:
        return empty
    xy = p[keep][inlier[:,0]>0]
    cells = len(np.unique(xy[:,0]//80+6*(xy[:,1]//67.5)))
    d = affine@np.array([239.5,134.5,1.])-[239.5,134.5]
    return np.r_[change,d*4.,(affine[:,0]-[1.,0.])*960.,len(xy),cells]


def small(im,boxes):
    a = cv2.resize(im,(480,270),interpolation=cv2.INTER_AREA)
    if boxes is None:
        return a,None
    mask = np.zeros_like(a)
    mask[5:-5,5:-5] = 255
    for l,t,r,b in boxes:
        cv2.rectangle(mask,(int(l//4)-5,int(t//4)-5),(int(r//4)+5,int(b//4)+5),0,-1)
    return a,mask


def screen(v,out,stamp):
    c = v.camera()
    path = out/"screen"/(v.name+".npz")
    if not path.exists():
        rows = []
        prev = None
        for j,im,boxes in local.native(v,c,np.arange(len(c.pts))):
            sample = small(im,boxes)
            if j:
                require(j==len(rows)+1,"nonsequential source scan")
                rows.append(screen_pair(prev,sample))
            prev = sample
        base.house.save(path,stamp=stamp,pts=c.pts,tb=v.w["tb"],source=v.w["source_sha256"],
                        mask=v.w["mask_sha256"],table=np.asarray(rows))
        print("native screen",v.name,len(rows),flush=True)
    a = arrays(path)
    require(str(a["stamp"])==stamp and str(a["source"])==v.w["source_sha256"] and
            str(a["mask"])==v.w["mask_sha256"] and np.array_equal(a["tb"],v.w["tb"]) and
            np.array_equal(a["pts"],c.pts) and a["table"].shape==(len(c.pts)-1,8),
            ("changed native exposure evidence",v.name))
    return path


def collect(views,out,workers):
    stamp = local.source_key(screen_pair,small,screen,local.native,local.edges.occlusions)
    dest = out/"screen"
    require(dest.resolve()==dest,"invalid exposure output")
    dest.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda v:screen(v,out,stamp),views))


def classify(a, stride, appearance=None):
    """Test direction and speed without a camera seed. Confirm at native resolution separately."""
    observed,ref,scatter = native.step_support(a,stride)
    x = a[:,:4]/stride[:,None]
    amp = np.linalg.norm(ref,axis=1)
    ratio = np.sum(x*ref,axis=1)/np.maximum(amp**2,1.e-9)
    speed = np.linalg.norm(x,axis=1)
    axis = np.linalg.norm(x-ref*ratio[:,None],axis=1)
    surge = observed&(ratio>1.45)&(ratio<3.75)&(axis<np.maximum(3.,speed*.15))
    held = observed&(speed<.35)&(amp>3.)
    if appearance is not None:
        from scipy.ndimage import median_filter
        near = median_filter(appearance,9,mode="mirror")
        held &= appearance<.1*np.maximum(.1,near)
        surge = observed&(ratio>1.48)&(ratio<3.8)&(axis<np.maximum(3.,speed*.16))&(amp>2.6)
    return NS(ratio=ratio,surge=surge,held=held,ref=ref,scatter=scatter)


def multiplier(a,j,ratio):
    """Use the two flanking steps during acceleration. Avoid estimating missing end tangents."""
    if 0<j<len(a)-1 and (a[[j-1,j+1],4:] >= [20,3]).all():
        ref = .5*(a[j-1,:4]+a[j+1,:4])
        if ref@ref>1.:
            ratio = .65*(a[j,:4]@ref/(ref@ref))+.35*ratio
    return int(np.clip(np.rint(ratio),2,3)),ratio


def measure(v,out,zdir,old):
    c = v.camera()
    screen_data = arrays(out/"screen"/(v.name+".npz"))
    t = screen_data["table"]
    period = v.w["step"]*v.w["tb"][0]/v.w["tb"][1]
    stride = np.diff(c.pts)/v.w["step"]
    require((stride>0).all() and np.array_equal(c.pts,screen_data["pts"]),"source time mismatch")
    prior = np.diff(c.time)/period
    quick = classify(t[:,2:],stride,t[:,0])
    flag = np.zeros(len(t),bool)
    for r in old:
        j = int(r["frame"])
        require(int(r["pts"])==c.pts[j] and int(r["next_pts"])==c.pts[j+1],"moved motion event")
        flag[j] = True
    require((flag|np.isclose(prior,stride)).all(),"lost prior interval")
    extra = (quick.surge|quick.held)&~flag
    stamp = local.source_key(steps.pack,steps.neighbourhood,steps.sample,native.raw_step,
                             local.native,local.edges.occlusions)
    a = np.full_like(t[:,2:],np.nan)
    a[:,4:] = 0.
    blocks = {}
    for folder,mask in ((zdir,flag),(out/"extra",extra)):
        if not mask.any():
            continue
        path = folder/(v.name+".npz")
        full = path.exists() and len(arrays(path)["checked"])==len(mask)
        z = steps.sample(v,c,path,np.ones_like(mask) if full else mask,stamp)
        wanted,_ = steps.neighbourhood(mask)
        a[wanted] = z["velocity"][wanted]
        for i in np.searchsorted(z["checked"],wanted):
            j = z["checked"][i]
            block = slice(*z["offsets"][i:i+2])
            p = z["points"][block][(z["flags"][block]&16)>0]
            if j in blocks:
                require(np.array_equal(blocks[j],p),"overlapping motion samples disagree")
            blocks[j] = p
    measured = classify(a,stride)
    rows,change = [],np.zeros(len(t),int)
    for j in np.flatnonzero(flag|extra):
        scale = prior[j]
        kind,ratio = "unchanged",measured.ratio[j]
        if not np.isclose(stride[j],prior[j]):
            kind = "existing"
        elif np.isclose(stride[j],1.) and measured.surge[j]:
            scale,ratio = multiplier(a/stride[:,None],j,ratio)
            kind = "surge"
        elif quick.held[j] and measured.held[j] and j+1<len(t) and measured.surge[j+1]:
            scale,kind = 0,"repeat"
        change[j] = round(scale-prior[j])
        rows.append(dict(name=v.name,pg=v.pg,mount=v.mount,frame=int(j),pts=int(c.pts[j]),
            next_pts=int(c.pts[j+1]),screen=int(quick.surge[j]),source_mad=t[j,0],
            changed_pixels=int(t[j,1]),prior_ms=prior[j]*period*1000.,tested_ms=scale*period*1000.,
            kind=kind,native=int(measured.surge[j]),matches=int(a[j,4]),cells=int(a[j,5]),
            dx=a[j,0],dy=a[j,1],ratio=measured.ratio[j],estimate=ratio))
    tracks = [np.c_[np.full(len(p),j),p] for j,p in sorted(blocks.items()) if len(p)]
    return NS(rows=rows,change=change,period=period,points=np.vstack(tracks) if tracks else np.empty((0,6)))


def path_uv(g,c,b):
    """Same point and presentation fraction for each clock, including repeated PTS images."""
    j = np.repeat(np.arange(len(c.pts)-1),3)
    t = np.c_[c.time[:-1],.5*(c.time[:-1]+c.time[1:]),c.time[1:]].ravel()
    z = c.project(g.core,j,b["xyz"][j],times=t)
    require(not z["status"].any() and np.isfinite(z["uv"]).all(),"lost midpoint probe")
    return z["uv"].reshape(-1,3,2)


def differences(d):
    return np.c_[np.linalg.norm(d[:,2]-d[:,0],axis=1),
                 np.linalg.norm(d[:,1]-.5*(d[:,0]+d[:,2]),axis=1)]


def motion(g,c,b,m,models):
    """Keep native flow fixed, measure centre, midpoint and implicit row feedback separately."""
    before = path_uv(g,c,b)
    rows = [row.copy() for row in m.rows]
    checks = {}
    p = m.points
    i = p[:,0].astype(int)
    for label,cam in models.items():
        require(np.array_equal(cam.pts,c.pts) and (np.diff(cam.time)>=0).all(),"invalid playback")
        uv = path_uv(g,cam,b)
        change = differences(uv-before)
        checks[label+"_step"],checks[label+"_bend"] = change.max(0)
        if not rows:
            continue
        sensitivity = differences(path_uv(g,sweep.altered(cam,np.r_[np.zeros(4),.001]),b)-uv)
        limits = curve.intervals(cam)
        pred,ok,_ = sweep.transfer(g,cam,i,i+1,p[:,1:3])
        require(ok.all(),"changed raw motion support")
        error = np.linalg.norm(pred-p[:,3:5],axis=1)
        for r in rows:
            j = r["frame"]
            s = slice(max(0,j-1),j+2)
            region = abs(i-j)<=4
            require(region.any(),"missing native motion window")
            values = dict(match=np.median(error[i==j]) if (i==j).any() else None,
                          nearby=np.median(error[region]),tail=np.percentile(error[region],95),
                          sampled=limits["sampled"][s].max(),reverse=limits["reverse_bound"][s].max(),
                          step_1ms=sensitivity[s,0].max(),bend_1ms=sensitivity[s,1].max(),
                          bend=change[s,1].max(),step=change[s,0].max())
            r.update({label+"_"+k:v for k,v in values.items()})
    return rows,checks


def timing(views,out,ledger,workers):
    def one(v):
        m = ledger[v.name]
        if not m.rows:
            return []
        g,c,_,b = base.panel.setup(v,out)
        return motion(g,c,b,m,dict(working=c,repair=m.start,clock=m.timed))[0]
    with ThreadPoolExecutor(workers) as pool:
        records = [r for chunk in pool.map(one,views) for r in chunk]
    csv_file(out/"timing.csv",records)
    return records


def probes(v,g,cm,b,ch,models,plan):
    """Evaluate the same presentation slots and visible world points on each local clock."""
    height = sweep.height
    shape = height.shape
    info = dict(name=v.name,pg=v.pg,mount=v.mount,visible=0,visible_mid=0,
                **{k:int(b[k]) for k in ("frames","middle","rows","added")})
    require(len(cm.pts)==info["frames"]==1+info["middle"],"incomplete clock")
    frame = np.arange(2*len(cm.pts)-1)//2
    def ticks(cam):
        require(np.array_equal(cam.pts,b["pts"]) and (np.diff(cam.time)>=0.).all(),"lost presentation tick")
        times = np.empty(len(frame))
        times[::2] = cam.time
        times[1::2] = (cam.time[:-1]+cam.time[1:])*.5
        return times
    plane = ch.plane
    qr = plane.local(shape.path(g,plan["instance"],plan["frame"]))[:2,0]
    sz = plane.coords(np.array([[u,y] for u in (0.,*qr,.5,1.) for y in (0.,.5,1.)]))
    def cap(theta):
        return height.edge_xyz(ch,0,np.linspace(ch.cut,1.,8),theta)
    for name,pts in (("camera",None),("panel",shape.surface(g,sz)),("cap",cap(np.zeros(8)))):
        if pts is None:
            tick,xyz = np.arange(len(frame)),b["xyz"][frame]
        else:
            tick = np.repeat(np.arange(len(frame)),len(pts))
            xyz = np.tile(pts,(len(frame),1))
        p = cm.project(g.core,frame[tick],xyz,times=ticks(cm)[tick])
        ok = p["status"]==0
        if pts is None:
            require(ok.all(),"working probe lost")
        else:
            ok &= (p["uv"]>=0.).all(1)&(p["uv"]<[1920.,1080.]).all(1)
        take = tick[ok]
        if name=="panel":
            info["visible"],info["visible_mid"] = (len(np.unique(take[take%2==i])) for i in (0,1))
        if not ok.any():
            continue
        for key,(theta,cam) in models.items():
            target = xyz
            if pts is not None:
                moved = height.surface(ch,sz,theta) if name=="panel" else cap(theta)
                target = moved[np.flatnonzero(ok)%len(pts)]
            r = cam.project(g.core,frame[take],target,times=ticks(cam)[take])
            require(not r["status"].any() and np.isfinite(r["uv"]).all(),"lost source or midpoint")
            delta = np.linalg.norm(r["uv"]-p["uv"][ok],axis=1)
            for i,suffix in enumerate(("","_mid")):
                info[key+"_"+name+suffix] = delta[take%2==i].max(initial=0.)
    return info


def texture(job,models):
    t,p,_,_ = job.texture
    i,k = t[:,:2].astype(int).T
    design = sweep.pair_design(t,p)
    slopes,errs,shape = [],[],[]
    for _,cam in models.values():
        uv,ok,_ = sweep.transfer(job.g,cam,i,k,t[:,2:4])
        require(ok.all(),"lost cross-frame evidence")
        y = t[:,4:6]-uv
        errs.append(np.linalg.norm(y,axis=1))
        shape.append(np.linalg.norm(sweep.affine_residual(design,y),axis=1))
        slopes.append([sweep.drift(t[use,2],y[use,1]) for use in
                       (design.ix==j for j in range(len(design.count)))])
    return dict(texture_slope=np.column_stack(slopes),texture_raw=np.column_stack(errs),
                texture_shape=np.column_stack(shape))


def windows(v,g,c,ctx,spec,models,events):
    """Raw sensor errors in each local window. Keep signed height separate from pan."""
    if not events:
        return []
    height = sweep.height
    result = []
    for batch,gf,a,st in base.house.packets(v,g,c):
        use = np.zeros(len(c.pts),bool)
        for r in events:
            j = r["frame"]
            use[max(0,j-6):j+8] = True
        keep = use[a["frame"]]
        if not keep.any():
            continue
        sub = base.panel.base.depth.subset(a,keep)
        row = base.sample(gf,c,sub,st[keep],batch,v.w["metres"],v.settings["house"])
        ch = height.chart(gf,v.w["metres"],ctx.plan,spec)
        row.partitions = height.tagged(ch,row,batch)
        labels = np.array([p["label"] for p in gf.paths.values()])[row.pid]
        values = []
        for theta,cam in models.values():
            p = cam.project(gf.core,row.j,height.moved(row,theta)[0])
            require(not p["status"].any(),"lost local absolute support")
            delta = row.uv-p["uv"]
            orient = np.where(abs(row.n[:,1])>=abs(row.n[:,0]),row.n[:,1],row.n[:,0])
            values.append(np.where(row.fixed,np.linalg.norm(delta,axis=1),
                                   np.sign(orient)*np.sum(delta*row.n,axis=1)))
        errors = np.column_stack(values)
        for r in events:
            mask = abs(row.j-r["frame"]-.5)<=6.5
            groups = [(key,row.group==i) for i,key in enumerate(("ice","rail","print"))]
            groups += [(s,labels==s) for s in np.unique(labels[mask&(row.group==1)])]
            groups += [("print_x",(row.group==2)&(abs(row.n[:,0])>.9)&~row.fixed)]
            for target,active in groups:
                if not (mask&active).any():
                    continue
                y = errors[mask&active]
                item = base.score(dict(name=v.name,batch=batch,pts=r["pts"],frame=r["frame"],
                                       kind=r["kind"],target=target),y,models)
                item.update({k+"_signed":val for k,val in zip(models,np.median(y,axis=0))})
                result.append(item)
    return result


def crossing(v,g,models,zdir):
    results = []
    for folder,trial in read(zdir/"repair"/"summary.json")["trials"].items():
        if v.name!=trial["name"]:
            continue
        a = arrays(zdir/"repair"/folder/"tracks.npz")
        require(str(a["camera"])==v.camera_sha and str(a["source"])==v.w["source_sha256"] and
                np.array_equal(v.camera().pts[a["frames"]],a["pts"]),"changed multi-frame comparisons")
        track = np.c_[np.repeat(a["frames"],a["counts"],axis=0),a["points"],
                      np.unpackbits(a["flags"][:,None],axis=1)[:,:4]]
        for r in curve.compare_step(g,models,track):
            results.append(dict(name=v.name,**r))
    return results


def replay(v,out,job,models,m,ctx,spec,data,prior):
    """Replay unchanged shots too. Identical projections can share evaluation, never drop rows."""
    height = sweep.height
    obs = height.obs
    g,c,cm,b = base.panel.setup(v,out) if job is None else (job.g,job.c,job.cm,job.clock)
    ch = height.chart(g,v.w["metres"],ctx.plan,spec)
    active = bool(int(prior["active"]))
    info = probes(v,g,cm,b,ch,models,ctx.plan)
    info["active"] = int(active)
    for k in ("rows","added","frames","middle","visible","visible_mid"):
        require(int(prior[k])==info[k],("changed clock or support",v.name,k))
    # No panel or cap samples in inactive cuts. Compute once for each distinct camera.
    keys,small,indices = [],{},[]
    for mode,(theta,cam) in models.items():
        ident = (id(cam),tuple(theta) if active else ())
        if ident not in keys:
            small[mode] = (theta,cam)
            keys.append(ident)
        indices.append(keys.index(ident))
    n,checks = obs.raw_scores(v,out,g,c,cm,ctx,small,spec,active)
    require(n==info["rows"],("lost source rows",v.name))
    if active:
        checks.update(obs.verified(job or NS(v=v,g=g,c=c,chart=ch),small,data)[0])
    if job is not None:
        checks.update(obs.outside(job,small))
        if hasattr(job,"stripe"):
            checks.update(obs.stripe_scores(job.stripe,small))
        checks.update(texture(job,small))
        checks.update(fitted(job,small,ctx.plan,spec["stripe"]["label"]))
    d = sweep.readings(v,out.parent/"panel_sweep")
    if d is not None:
        checks["grid"] = sweep.stripe_grid(d,small)
    if len(small)<len(models):
        checks = {k:(np.broadcast_to(a,(len(a),len(models))) if len(small)==1 else a[:,indices])
                  for k,a in checks.items()}
    cams = {k:c0 for k,(_,c0) in models.items()}
    detail = NS(fixed=[],cross=[],windows=[],motion=[])
    if v.name==spec["stripe"]["shot"]:
        detail.fixed = list(sweep.source_pairs(d,checks["grid"],models))
    zdir = out.parent/"panel_sweep"/"steps"
    detail.cross = crossing(v,g,cams,zdir)
    detail.windows = windows(v,g,c,ctx,spec,models,m.rows)
    detail.motion,delta = motion(g,c,b,m,cams)
    info.update(delta)
    return info,checks,detail


def verify(tested,metrics,out,fixed):
    load = base.motion.base.corners.read_rows
    parent = out.parent/"panel_height"
    old = read(out.parent/"panel_sweep"/"summary.json")["totals"]
    counts = {k:sum(r[k] for r,_,_ in tested) for k in ("frames","middle","rows","added","visible","visible_mid")}
    counts.update(shots=len(tested),programmes=len({r["pg"] for r,_,_ in tested}),held_out=0)
    require(all(old[k]==v for k,v in counts.items()),"incomplete exposure replay")
    lookup = {(a["group"],a["target"]):a for a in metrics}
    prev = list(load(parent/"metrics.csv"))
    for r in prev:
        a = lookup[r["group"],r["target"]]
        require(a["n"]==int(r["n"]) and all(abs(float(r[k])-a[k])<1.e-5 for k in
                ("working_median","working_p95")),("different working population",r["group"],r["target"]))
    prior = load(parent/"stripe_fixed_columns.csv")
    require(len(prior)==len(fixed)>0,"lost fixed-column pairs")
    for a,b in zip(prior,fixed):
        require(all(int(a[k])==b[k] for k in ("pts","segment","frame")) and
                int(a["nl"])==b["left"] and int(a["nr"])==b["right"] and
                abs(float(a["working"])-b["working"])<.001,("changed paint columns",b["pts"]))
    counts.update(verified=len(prev),fixed=len(fixed),texture=lookup["all","texture_raw"]["n"],
                  pairs=lookup["all","texture_slope"]["n"],grid=lookup["all","grid"]["n"])
    require(counts["grid"]==old["grid"],"different paint grid")
    return counts


def selection(name,m,detail,limits):
    """One decision per complete spline, including the adjoining steps and every changed window."""
    events = detail.motion
    result = dict(name=name,changed=int(m.change.any()),windows=int(np.count_nonzero(m.change)),
                  match_growth=0.,nearby_growth=0.,tail_growth=0.,material_growth=0.,reason="")
    if not result["changed"]:
        result["action"] = "working"
        return result
    reasons = []
    for r in events:
        for k in ("match","nearby","tail"):
            if r["local_"+k] is None:
                if m.change[r["frame"]]:
                    reasons.append("missing_motion")
                continue
            rise = r["local_"+k]-r["working_"+k]
            result[k+"_growth"] = max(result[k+"_growth"],rise)
            if rise>limits["flow_px"]:
                reasons.append(k)
        if m.change[r["frame"]] and r["local_sampled"]>r["working_sampled"]+1.e-6:
            reasons.append("curvature")
    for r in detail.windows:
        if r["target"] not in ("ice","rail","print"):
            continue
        rise = r["local_p95"]-r["working_p95"]
        result["material_growth"] = max(result["material_growth"],rise)
        if rise>limits["material_px"]:
            reasons.append(r["batch"]+"_"+r["target"])
    result["reason"] = ",".join(sorted(set(reasons)))
    result["action"] = "review" if reasons else "local"
    return result


def fitted(job,models,plan,stripe):
    """Keep solver identities and added pixels separate from unedited archive scores."""
    height = sweep.height
    chunks = {}
    for r in job.data:
        if r.name not in ("current","archive","recovered","bands","exterior","stripe"):
            continue
        ch = r.partitions.ch
        key = np.array(list(r.g.paths))[r.pid]
        label = np.array([p["label"] for p in r.g.paths.values()])[r.pid]
        panel = label==plan["instance"]
        qr = panel&np.char.endswith(key,"."+plan["frame"].split(".")[-1])
        masks = {"print":panel,"qr":qr,"ice":r.group==0,
                 "stripe":label==stripe}
        for k,use in masks.items():
            take = use&(r.weight>0.)
            if not take.any():
                continue
            part = height.source.subset(r,take)
            part.partitions = height.tagged(ch,part,r.name)
            err = []
            for theta,cam in models.values():
                p = cam.project(job.g.core,part.j,height.moved(part,theta)[0])
                require(not p["status"].any(),"lost fitted material")
                delta = part.uv-p["uv"]
                err.append(np.where(part.fixed,np.linalg.norm(delta,axis=1),np.sum(part.n*delta,axis=1)))
            chunks.setdefault("fit_"+r.name+"_"+k,[]).append(np.column_stack(err))
    return {k:np.vstack(v) for k,v in chunks.items()}


def cut_probes(v,out,m):
    """Find unconstrained end excursions even when the two measured endpoints look ordinary."""
    c = v.camera()
    mask = np.zeros(len(c.pts)-1,bool)
    sample = curve.intervals(c)["sampled"]
    mask[[0,-1]] = sample[[0,-1]]>8.
    for r in m.rows:
        mask[r["frame"]] = False
    if not mask.any():
        return False
    stamp = local.source_key(steps.pack,steps.neighbourhood,steps.sample,native.raw_step,
                             local.native,local.edges.occlusions)
    (out/"cuts").mkdir(exist_ok=True)
    path = out/"cuts"/(v.name+".npz")
    z = steps.sample(v,c,path,mask,stamp)
    screen_data = arrays(out/"screen"/path.name)["table"]
    blocks = [m.points]
    for k,j in enumerate(z["checked"]):
        block = slice(*z["offsets"][k:k+2])
        p = z["points"][block][(z["flags"][block]&16)>0]
        previous = m.points[m.points[:,0]==j,1:]
        if len(previous):
            require(np.array_equal(previous,p),"inconsistent cut measurements")
        elif len(p):
            blocks.append(np.c_[np.full(len(p),j),p])
    m.points = np.vstack(blocks)
    m.points = m.points[np.argsort(m.points[:,0],kind="stable")]
    for j in np.flatnonzero(mask):
        dx,dy,_,_,n,cells = z["velocity"][j]
        supported = n>=20 and cells>=3
        ms = 1000.*(c.time[j+1]-c.time[j])
        m.change[j] = supported
        m.rows.append(dict(name=v.name,pg=v.pg,mount=v.mount,frame=int(j),pts=int(c.pts[j]),
            next_pts=int(c.pts[j+1]),screen=0,source_mad=screen_data[j,0],changed_pixels=int(screen_data[j,1]),
            prior_ms=ms,tested_ms=ms,kind="cut" if supported else "cut_weak",native=0,matches=int(n),
            cells=int(cells),dx=dx,dy=dy,ratio=None,estimate=None))
    m.rows.sort(key=lambda r:r["frame"])
    m.cut_stamp = local.source_key(cut_probes)+steps.digest(path)
    return True
