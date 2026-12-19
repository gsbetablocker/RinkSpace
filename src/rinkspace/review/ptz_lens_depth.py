"""Separate fixed-trajectory optical effects, same-column depth and print identities."""
from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np

from . import ptz_exposure_clock as replay, ptz_panel_recovery as ink
from .ptz_inputs import frames, read, require
from ..session import ptz_house_support as support

sweep = replay.sweep
height = sweep.height
obs, base = height.obs, height.base


def attribution(job, other):
    """Change one parameter at a time on identical controls, in both directions."""
    a = job.parent
    require(np.array_equal(a.pts,other.pts) and np.array_equal(a.time,other.time),"changed exposure grid")
    change = (other.rig-a.rig)[sweep.SLOTS]
    start = sweep.altered(other,-change)
    require(np.allclose(start.rig,a.rig,rtol=0.,atol=1.e-12),"unexplained optical change")
    models = dict(start=(None,start), end=(None,other))
    for key,d in zip(sweep.PARAMS,np.diag(change)):
        models["only_"+key] = (None,sweep.altered(start,d))
        models["without_"+key] = (None,sweep.altered(other,-d))
    stats = replay.texture(job,models)
    for i,key in enumerate(models):
        yield dict(name=job.v.name,variant=key,**{k:np.percentile(abs(y[:,i]),95) for k,y in stats.items()})


def section(job, config):
    """Re-read a rail and a ring at the same native x, even when only one has a prior sample."""
    v,g,c = job.v,job.g,job.c
    centre, = np.flatnonzero(c.pts==config["pts"])
    use = abs(np.arange(len(c.pts))-centre-.5)<=config["half_frames"]-.5
    take = next((a,st) for name,_,a,st in base.house.packets(v,g,c) if name=="current")
    a,st = take
    label = np.array([p["label"] for p in g.paths.values()])[a["path"]]
    ii = np.flatnonzero(use[a["frame"]]&np.isin(label,config["rings"])&~a["fixed"])
    require(len(ii),"no ring evidence")
    part = base.panel.base.depth.subset(a,ii)
    r = base.sample(g,c,part,st[ii],"current",job.m,v.settings["house"])
    r.s,r.label,r.row = st[ii],label[ii],a["row"][ii]
    x = r.uv[:,0]
    keys = obs.limits(g,job.chart.label)
    r.rails = (keys[0],keys[-1])
    seed = np.zeros(len(ii))
    for j in np.unique(r.j):
        rail = np.flatnonzero((label=="board.bottom")&(a["frame"]==j))
        require(len(rail),"cannot localise the visible wall")
        k = np.argmin(abs(x[r.j==j,None]-a["uv"][rail,0]),axis=1)
        seed[r.j==j] = st[rail[k]]
    return measure(job,r,seed,use)


def measure(job,r,seed,use):
    v,g,c = job.v,job.g,job.c
    x = r.uv[:,0]
    top,toe = [obs.curve(g,c,k,seed,r.j,x,job.m) for k in r.rails]
    r.station = toe.s
    loc = np.c_[r.j,seed,x,top.y,top.slope,x,toe.y,toe.slope]
    paths = list(g.paths.values())
    origin = np.array([paths[k]["parameters"][:3] for k in r.pid])
    centre_px = c.project(g.core,r.j,origin)
    require(not centre_px["status"].any(),"invisible ring centre")
    inward = np.sign(np.sum(r.n*(centre_px["uv"]-r.start),axis=1))
    sense = inward*np.where(np.char.endswith(r.label,":middle"),1.,-1.)
    tr = obs.shape.tr
    masks = tr.edges.mask_data(v)
    rails = np.zeros((len(x),2,15))
    rails[:,:,0] = 3.
    signal = np.zeros((len(x),4))
    seen = []
    order = np.argsort(r.j)
    left,right = np.searchsorted(r.j[order],np.arange(len(c.pts))[:,None]+[0,1]).T
    for start,stop in tr.edges.intervals(use):
        for t,planes,gate in frames(v.w,c.pts[start:stop]):
            j = start+t
            if not use[j]:
                continue
            seen.append(j)
            k = order[left[j]:right[j]]
            if not len(k):
                continue
            boxes = tr.edges.occlusions(v,c,masks,j,gate)
            ok = k[top.valid[k]&toe.valid[k]]
            if len(ok):
                rails[ok] = tr.co_rails(planes,boxes,loc[ok])
            signal[k] = support.verify(planes[0],boxes,r.uv[k],r.n[k],sense[k])
    require(np.array_equal(seen,np.flatnonzero(use)),"missing native exposure")
    r.readings,r.signal = rails, signal
    r.y = np.c_[top.y+rails[:,0,1],toe.y-rails[:,1,1],
                r.uv[:,1]+np.divide(signal[:,2],r.n[:,1],where=abs(r.n[:,1])>.94,out=np.zeros(len(x)))]
    r.valid = np.c_[rails[:,:,0]==0,(signal[:,1]>0)&(abs(r.n[:,1])>.94)]
    r.near = sense*np.sign(r.n[:,1])*np.where(np.char.endswith(r.label,":middle"),-1.,1.)>0.
    return r


def depth(job, r, models):
    """Observe and project at fixed image x. Preserve failed attempts, do not pool adjacent frames."""
    x = r.uv[:,0]
    values = {}
    common = r.valid.copy()
    for key,cam in models.items():
        cols = [obs.curve(job.g,cam,k,r.station,r.j,x,job.m) for k in r.rails]
        y = np.zeros(len(x))
        for pid in np.unique(r.pid):
            use = r.pid==pid
            circle = obs.curve(job.g,cam,job.g.keys[pid],r.s[use],r.j[use],x[use],job.m)
            common[use,2] &= circle.valid
            y[use] = circle.y
        common[:,:2] &= np.column_stack([v.valid for v in cols])
        err = r.y-np.c_[cols[0].y,cols[1].y,y]
        values[key] = err
    for i,j in enumerate(r.j):
        row = dict(name=job.v.name,frame=j,pts=job.c.pts[j],target=r.label[i],row=r.row[i],
                   x=x[i],y=r.uv[i,1],depth_m=r.depth[i],cap_code=r.readings[i,0,0],
                   toe_code=r.readings[i,1,0],ring_valid=int(r.valid[i,2]),strength=r.signal[i,3],
                   cap_width=r.readings[i,0,3],kick_width=r.readings[i,1,3])
        row["matched"] = int(common[i,2])
        row.update(zip(("cap","toe","ring"),np.where(r.valid[i],r.y[i],np.nan)))
        for key,y in values.items():
            top,bottom,ring = np.where(common[i],y[i],np.nan)
            row.update({key+"_cap":top,key+"_toe":bottom,key+"_ring":ring,
                        key+"_height":bottom-top,key+"_gap":ring-bottom})
        yield row


def peaks(raw, valid, polarity):
    """Signed wide scan independent of camera error. Require neighbouring tangents and a unique edge."""
    from scipy.ndimage import gaussian_filter1d
    smooth = gaussian_filter1d(raw.astype(float),1.1,axis=-1)
    gradient = np.gradient(smooth,axis=-1)*polarity[:,None,None]
    safe = np.zeros_like(valid)
    safe[:,4:-4] = np.lib.stride_tricks.sliding_window_view(valid,9,axis=1).all(-1)
    u = np.arange(raw.shape[-1])-raw.shape[-1]//2
    k = np.argmax(np.where(safe[:,None],gradient,-np.inf),axis=2).clip(4,len(u)-5)
    i,h = np.indices(k.shape)
    l,a,b = [gradient[i,h,k+step] for step in (-1,0,1)]
    x = u[k]+np.clip(.5*(b-l)/np.maximum(2*a-l-b,1.e-8),-.5,.5)
    contrast = (smooth[i,h,k+4]-smooth[i,h,k-4])*polarity[:,None]
    other = np.max(np.where(safe[:,None]&(abs(u-u[k][:,:,None])>5.),gradient,0.),axis=2)
    good = safe[i,k]&(a>=l)&(a>=b)&(a>=2.)&(contrast>=13.)&(other<.85*a)
    coherent = good&(abs(x-x[:,1,None])<=1.5)
    ok = coherent[:,1]&(coherent.sum(1)>=2)
    return np.median(x,axis=1),ok,a[:,1],other[:,1]


def scan(v,c,j,d):
    """Measure the same signed transition across the original search direction on native luma."""
    import cv2
    edges = obs.shape.edges
    masks = edges.mask_data(v)
    raw = np.zeros((len(j),3,57),np.uint8)
    valid = np.zeros((len(j),57),bool)
    seen = np.zeros(len(j),bool)
    for start,stop in edges.intervals(np.isin(np.arange(len(c.pts)),j)):
        for k,planes,gate in frames(v.w,c.pts[start:stop]):
            t = start+k
            take = j==t
            if not take.any():
                continue
            require(not seen[take].any(),"duplicate print exposure")
            seen[take] = True
            boxes = edges.occlusions(v,c,masks,t,gate)
            if boxes is None:
                continue
            n = d["search_normal"][take]
            tangent = n[:,::-1]*[-1.,1.]
            grid = d["search_uv"][take,None]+n[:,None]*np.arange(-28.,29.)[:,None]
            safe = ~edges.footprint(grid.reshape(-1,2),np.array([3.,3.]),boxes).reshape(-1,57)
            valid[take] = safe & (grid>3.).all(2) & (grid<[1916.,1076.]).all(2)
            uv = grid[:,None]+tangent[:,None,None]*np.array([-2.,0.,2.])[:,None,None]
            raw[take] = cv2.remap(planes[0],uv.reshape(-1,57,2).astype("f"),
                                  None,cv2.INTER_LINEAR).reshape(-1,3,57)
    require(seen.all(),"incomplete archive scan")
    return peaks(raw,valid,d["polarity"])


def profiles(job,ctx,folder):
    """Reproduce the original search and separate absolute shift, template change and finite search support."""
    rec = base.previous.recovery
    v,g,c = job.v,job.g,job.c
    profile = ctx.profiles[v.name]
    cfg = read(ctx.root/"ptz_panel_recovery.json")
    seed = rec.seed_camera(ctx.root/cfg["search_camera"][v.name],v,c,profile)
    _,gf,a,st = next(p for p in base.house.packets(v,g,c) if p[0]=="archive")
    ix = base.panel.select(gf,a,ctx.plan["instance"])
    match,_ = rec.replay_search(v,g,gf,c,seed,a,ix,ctx.plan,profile)
    idx = np.array(list(match))
    d = np.array(list(match.values()))
    j = a["frame"][idx]
    require(np.array_equal(d["pts"],c.pts[j]) and np.array_equal(d["uv"],a["uv"][idx]),
            "unmatched search row")
    sz,part = base.panel.locations(gf,a["path"][idx],d["station"],ctx.plan)
    world = obs.shape.surface(gf,sz)
    n = d["search_normal"]
    require(np.max(abs(np.linalg.norm(n,axis=1)-1.))<1.e-5,"invalid scan orientation")
    def shift(cam):
        p = cam.project(gf.core,j,world)
        require(not p["status"].any(),"lost ink site")
        return np.sum(n*(p["uv"]-d["search_uv"]),axis=1)
    centre,control = shift(c),shift(job.cm)
    qr = np.char.startswith(part,"qr_")
    change = np.full(len(j),np.nan)
    pid = np.array([g.keys.index(key) for key in d["path"][qr]])
    target,branch = base.panel.locations(g,pid,d["station"][qr],ctx.plan)
    require(np.array_equal(branch,part[qr]),"QR side changed")
    p = c.project(g.core,j[qr],obs.shape.surface(g,target))
    require(not p["status"].any(),"invalid current frame")
    change[qr] = np.sum(n[qr]*(p["uv"]-d["search_uv"][qr]),axis=1)-centre[qr]
    offset,valid,peak,competitor = scan(v,c,j,d)
    prior = {int(r["row"]):r for r in base.motion.base.corners.read_rows(folder/"panel_recovery"/"recovery.csv")
             if r["name"]==v.name and r["batch"]=="archive"}
    protected = a["fixed"][idx]|a["gate_row"][idx]|d["station_fixed"]
    revised = np.zeros(len(idx),bool)
    direct = np.full(len(idx),np.nan)
    edge_x = np.full(len(idx),np.nan)
    current_x = np.full(len(idx),np.nan)
    for i,address in enumerate(a["row"][idx]):
        r = prior.get(int(address))
        if r is None:
            continue
        require(int(r["pts"])==c.pts[j[i]] and float(r["x"])==d["uv"][i,0],"different recovery pixel")
        protected[i] |= bool(int(r["protected"]))
        revised[i] = bool(int(r["rebind"]) or int(r["reread"]))
        if int(r["confirmed"]) and r["feature"].startswith("qr_"):
            direct[i] = float(r["luma_x"])
            edge_x[i] = float(r["projected"])
    for feature,segment in (("qr_left",3),("qr_right",1)):
        sel = (part==feature)&np.isfinite(direct)
        if not sel.any():
            continue
        path = ink.path_id(g,ctx.plan["instance"],ctx.plan["frame"].split(".")[-1])
        current_x[sel] = ink.intersect(g,c,path,j[sel],d["uv"][sel,1],"left",segment)[:,0]
    radius = profile["radius_px"]
    clipped = (abs(centre)>radius)&(abs(control)>radius)&(centre*control>0.)
    # A peak in the extended scan must repeat at another height or station and in a second exposure.
    accepted = valid & (abs(offset-centre)<3.) & (abs(offset-control)<4.)
    repeat = np.zeros(len(idx),bool)
    part = np.where(qr,part,d["path"])
    for path in np.unique(part):
        ii = np.flatnonzero(part==path)
        repeat[ii] = ink.repeats(j[ii],d["station"][ii],offset[ii]-centre[ii],accepted[ii],
                                min_span=.01,tolerance=2.)
    use = clipped & repeat & (abs(offset)>radius+1.) & (abs(offset-d["offset_px"])>3.)
    use &= ~protected & ~revised
    tag = np.where(qr,part,np.where(np.char.find(part,".phones.")>=0,"phones","letters"))
    return NS(g=gf,ix=ix,idx=idx,local=np.searchsorted(ix,idx),row=a["row"][idx],d=d,j=j,
              edge_x=edge_x,current_x=current_x,qr=qr,search=a["path"][idx],
              xyz=world,n=n,tag=tag,part=part,protected=protected,revised=revised,centre=centre,
              control=control,change=change,offset=offset,valid=valid,peak=peak,competitor=competitor,
              repeat=repeat,clipped=clipped,use=use,direct=direct,radius=radius)


def reliability(z,sigma):
    """Conservative precision for an unrecoverable finite search, conditional on a native witness.

    A direct same-exposure QR measurement is required. No rescue or relabelling of
    protected, previously recovered, or independently repeated transitions.
    """
    witness = np.isfinite(z.direct+z.current_x) & (abs(z.direct-z.current_x)<=3.)
    witness &= abs(z.direct-z.d["search_uv"][:,0])>z.radius+1.
    groups,counts = np.unique(z.j[witness],return_counts=True)
    paired = np.isin(z.j,groups[counts>=2])
    miss = np.minimum(abs(z.centre),abs(z.control))-z.radius
    eligible = z.clipped & paired & ~(z.protected|z.revised|z.repeat)
    # Two template positions exist for the white frame. Use the smaller discrepancy.
    other = z.centre+np.nan_to_num(z.change)
    miss = np.minimum(miss,abs(other)-z.radius)
    eligible &= (other*z.centre>0.) & (miss>sigma) & (abs(z.n[:,0])>.75)
    factor = np.where(eligible,1./np.hypot(1.,miss/sigma),1.)
    require((factor>0.).all() and (factor<=1.).all(),"invalid finite-window precision")
    return paired,factor


def ink_metrics(job,z,models,plan):
    """Unchanged archive, solver-side identity, and measured white frame at the same row."""
    r = next(row for row in job.data if row.name=="archive")
    idx = r.partitions.p[z.local]
    require(np.array_equal(r.j[idx],z.j) and np.array_equal(r.uv[idx],z.d["uv"]),"moved archive UV")
    errors = base.residuals(height.source.subset(r,idx),list(models.values()))
    checks = {}
    for tag,mask in (("rebound",z.revised),("censored",z.factor<1.),
                     ("unrevised",~z.revised),("repeated",z.repeat&~z.revised)):
        if mask.any():
            checks["ink_"+tag] = errors[mask]
    for key,segment in (("qr_left",3),("qr_right",1)):
        ii = np.flatnonzero(np.isfinite(z.direct)&(z.tag==key))
        if not len(ii):
            continue
        for edition,g in (("archive",z.g),("current",job.g)):
            path = ink.path_id(g,plan["instance"],plan["frame"].split(".")[-1])
            xs = np.column_stack([ink.intersect(g,c,path,z.j[ii],z.d["uv"][ii,1],"left",segment)[:,0]
                                  for c in models.values()])
            valid = np.isfinite(xs).all(1)
            require(valid.any(),"no matched white frame")
            checks["direct_"+key+"_"+edition] = z.direct[ii[valid],None]-xs[valid]
    return checks


def ink_log(z):
    for i in range(len(z.row)):
        yield dict(row=z.row[i],pts=z.d["pts"][i],frame=z.j[i],part=z.part[i],category=z.tag[i],
                   x=z.d["uv"][i,0],y=z.d["uv"][i,1],seed_x=z.d["search_uv"][i,0],
                   seed_y=z.d["search_uv"][i,1],radius=z.radius,normal_x=z.n[i,0],normal_y=z.n[i,1],
                   camera=z.centre[i],control=z.control[i],template=z.change[i],clipped=int(z.clipped[i]),
                   peak=z.peak[i],competitor=z.competitor[i],wide=z.offset[i] if z.valid[i] else None,
                   repeated=int(z.repeat[i]),protected=int(z.protected[i]),previous=int(z.revised[i]),
                   direct_x=z.direct[i],archive_x=z.edge_x[i],current_x=z.current_x[i],
                   paired=int(z.paired[i]),multiplier=z.factor[i])


def adjacent(job, config):
    """Enumerate original sliding ring samples with a same-exposure seed on the visible wall."""
    from scipy.spatial import cKDTree
    v,g,c = job.v,job.g,job.c
    a,st = next((a,st) for name,_,a,st in base.house.packets(v,g,c) if name=="current")
    labels = np.array([p["label"] for p in g.paths.values()])[a["path"]]
    ii = np.flatnonzero(np.isin(labels,config["rings"])&~a["fixed"])
    wall = np.flatnonzero(labels=="board.bottom")
    if not len(ii) or not len(wall):
        return len(ii),None
    addr = np.c_[a["frame"]*2000.,a["uv"][:,0]]
    distance,index = cKDTree(addr[wall]).query(addr[ii])
    sub = base.panel.base.depth.subset(a,ii)
    r = base.sample(g,c,sub,st[ii],"current",job.m,v.settings["house"])
    use = (abs(r.n[:,1])>.94)&(distance<=config["seed_distance_px"])
    if not use.any():
        return len(ii),None
    r = height.source.subset(r,use)
    r.s,r.label,r.row = st[ii[use]],labels[ii[use]],a["row"][ii[use]]
    seed = wall[index[use]]
    require(np.array_equal(r.j,a["frame"][seed]),"cross-exposure seed")
    keys = obs.limits(g,job.chart.label)
    r.rails = (keys[0],keys[-1])
    return len(ii),measure(job,r,st[seed],np.isin(np.arange(len(c.pts)),r.j))


def survey(v,out,config,label,selected,stamp):
    """Save compact original addresses, detection failures and matched readings, with no new fit votes."""
    from .ptz_replay import arrays
    path = out/"sections"/(v.name+".npz")
    if path.exists() and str(arrays(path)["stamp"])==stamp:
        return arrays(path)
    g,c,_,_ = base.panel.setup(v,out)
    job = NS(v=v,c=c,g=g,m=v.w["metres"],chart=NS(label=label))
    total,r = adjacent(job,config)
    record = dict(stamp=stamp,total=total)
    if r is not None:
        common = r.valid.copy()
        for key,cam in (("working",c),("selected",selected)):
            col = obs.curve(g,cam,r.rails[1],r.station,r.j,r.uv[:,0],job.m)
            common[:,1] &= col.valid
            ring = np.zeros(len(r.j))
            for pid in np.unique(r.pid):
                use = r.pid==pid
                b = obs.curve(g,cam,g.keys[pid],r.s[use],r.j[use],r.uv[use,0],job.m)
                common[use,2] &= b.valid
                ring[use] = b.y
            if key=="working":
                pose = c.pose(g.core,c.time[r.j])
                depth = np.sum((col.xyz-pose["centre"])*pose["rotation"][:,2],axis=1)*job.m
                record.update(delta_m=(depth-r.depth).astype("f"),focal=pose["fx"].astype("f"))
            record[key] = np.c_[r.y[:,1]-col.y,r.y[:,2]-ring].astype("f")
        record.update(row=r.row,frame=r.j,pts=c.pts[r.j],x=r.uv[:,0].astype("f"),near=r.near,
                      outer=np.char.endswith(r.label,":outer"),valid=common[:,1:].all(1),
                      toe_code=r.readings[:,1,0].astype(np.int8),ring_ok=r.valid[:,2],
                      y=np.where(r.valid[:,1:],r.y[:,1:],np.nan).astype("f"))
    if r is None:
        return record
    base.house.save(path,**record)
    return arrays(path)


def per_exposure(frame,value):
    """One median per supported exposure so dense rows cannot dominate a shot."""
    order = np.argsort(frame,kind="stable")
    cuts = np.flatnonzero(np.diff(frame[order]))+1
    return np.array([np.median(value[k],axis=0) for k in np.split(order,cuts) if len(k)])


def summaries(v,z):
    """Preserve the full coverage denominator. Separate the two sides of both rings."""
    summary = dict(name=v.name,pg=v.pg,mount=v.mount,sliding=int(z["total"]),attempts=0,
                   frames=0,accepted=0,paired_frames=0,ring=0,toe=0,paired_depth=0)
    rows = []
    if "valid" not in z:
        return summary,rows
    j,valid = z["frame"],z["valid"]
    require(np.array_equal(z["pts"],v.camera().pts[j]),"wrong section time")
    deeper = z["delta_m"]>=5.
    summary.update(attempts=len(j),frames=len(np.unique(j)),accepted=int(valid.sum()),
                   paired_frames=len(np.unique(j[valid])),ring=int(z["ring_ok"].sum()),
                   toe=int((z["toe_code"]==0).sum()),paired_depth=int((valid&deeper).sum()))
    for target,ring in (("outer",z["outer"]),("middle",~z["outer"])):
        for side,arc in (("near",z["near"]),("far",~z["near"])):
            take = valid&ring&arc
            if not take.any():
                continue
            row = dict(name=v.name,pg=v.pg,mount=v.mount,target=target,side=side,
                       n=int(take.sum()),frames=len(np.unique(j[take])))
            for key in ("x","focal","delta_m"):
                row[key] = np.median(per_exposure(j[take],z[key][take]))
            for mode in ("working","selected"):
                toe,ice = z[mode][take].T
                med = per_exposure(j[take],np.c_[toe,ice,ice-toe])
                for k,y in zip(("toe","ring","gap"),med.T):
                    row[mode+"_"+k] = np.median(y)
                    row[mode+"_"+k+"_p95"] = np.percentile(abs(y),95)
                row[mode+"_positive"] = (med[:,2]>0.).mean()
            rows.append(row)
    return summary,rows


def arc_pairs(frame,x,near,valid):
    """One-to-one mutual nearest samples, on the same ring in the same presentation."""
    from scipy.spatial import cKDTree
    i,k = (np.flatnonzero(valid&(near==side)) for side in (True,False))
    if not len(i) or not len(k):
        return i[:0],k[:0]
    a = np.c_[frame*2000.,x]
    dist,b = cKDTree(a[k]).query(a[i])
    _,c = cKDTree(a[i]).query(a[k])
    use = (dist<=24.)&(c[b]==np.arange(len(i)))&(frame[i]==frame[k[b]])
    return i[use],k[b[use]]


def separation(v,z):
    """Compare arc spacing separately from translation relative to the wall, one vote per exposure."""
    if "valid" not in z:
        return
    for target,mask in (("outer",z["outer"]),("middle",~z["outer"])):
        near,far = arc_pairs(z["frame"],z["x"],z["near"],mask&z["valid"])
        for limit in (24.,1.):
            valid = abs(z["x"][near]-z["x"][far])<=limit
            if not valid.any():
                continue
            i,k = near[valid],far[valid]
            j = z["frame"][i]
            row = dict(name=v.name,pg=v.pg,mount=v.mount,target=target,dx_max=limit,n=len(i),
                       frames=len(np.unique(j)),first=int(z["pts"][i].min()),last=int(z["pts"][i].max()))
            row["span_px"] = np.median(per_exposure(j,z["y"][i,1]-z["y"][k,1]))
            for mode in ("working","selected"):
                a,b = z[mode][i],z[mode][k]
                u,w = a[:,1]-a[:,0],b[:,1]-b[:,0]
                y = per_exposure(j,np.c_[.5*(u+w),u-w,a[:,1]-b[:,1],a[:,0]-b[:,0]])
                for name,val in zip(("mid","span","ice","toe"),y.T):
                    row[mode+"_"+name] = np.median(val)
                    row[mode+"_"+name+"_p95"] = np.percentile(abs(val),95)
            yield row
