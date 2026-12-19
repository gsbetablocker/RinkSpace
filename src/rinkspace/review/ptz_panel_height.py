"""Measure the six edges of the cap, print and kickplate at common native columns."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import ptz_panel_shape as shape, ptz_panel_join as joins, ptz_rig_balance as gap
from .ptz_inputs import digest, frames, read, require
from .ptz_replay import arrays
from .ptz_audit import save_json

base = gap.rig.base
EDGES = ("cap", "cap_inner", "print_top", "print_bottom", "kick_inner", "toe")
# Codes apply independently to the lower print edge and the yellow strip.
REASONS = ("ok", "projection", "clip", "mask", "weak", "competing", "inconsistent", "order")


def limits(g, label):
    def one(name):
        key, = [k for k,p in g.paths.items() if p["label"] == name]
        return key
    panel = [next(k for k,p in g.paths.items() if p["label"] == label and k.endswith("."+s))
             for s in ("top_edge", "bottom_edge")]
    return one("board.top"), *panel, one("board.bottom")


def curve(g, cam, key, initial, j, x, metres):
    """Locate x on a real spatial edge. Also recover its tangent and fixed-column scale."""
    s = initial.copy()
    for _ in range(6):
        xyz, tangent = g.at(key, s)
        p = cam.project(g.core, j, xyz, jac=True)
        t = np.einsum("nij,nj->ni", p["jacobian_xyz"], tangent)
        safe = (p["status"] == 0) & (abs(t[:,0]) > 1.e-4)
        dx = x-p["uv"][:,0]
        if np.max(abs(dx[safe]), initial=0.) < .0001:
            break
        ds = np.divide(dx, t[:,0], out=np.zeros(len(s)), where=safe)
        s += np.clip(ds, -.05, .05)
    slope = np.divide(t[:,1], t[:,0], out=np.zeros(len(s)), where=safe)
    dz = (p["jacobian_xyz"][:,1,2]-slope*p["jacobian_xyz"][:,0,2])/(metres*1000.)
    valid = safe & (abs(dx) < .001) & (abs(slope) < .4) & (dz < -.01)
    if g.paths[key]["kind"] == 8:
        valid &= (s >= 0.) & (s <= 1.)
    else:
        valid &= abs(s-initial) < .02
    return SimpleNamespace(s=s, y=p["uv"][:,1], slope=slope, dz=dz, valid=valid, xyz=xyz)


def coordinates(g, cam, label, j, x, u, metres):
    keys = limits(g, label)
    plane = shape.Plane.create(g, label)
    a = plane.origin[0]+u*plane.axes[0,0]
    return [curve(g, cam, k, s, j, x, metres) for k,s in zip(keys, (a,u,1.-u,a))]


def print_edge(raw):
    """Dark blue to white. Demand consistent luminance flanks in at least two parallel columns."""
    n = len(raw)
    y, u, _ = np.moveaxis(raw.astype(float), 2, 0)
    y = y.reshape(n*3, 65)
    offset = shape.peak(y, np.ones(len(y), bool), np.ones(len(y)), 21, 1.7, 12.).reshape(n,3)
    ok = np.isfinite(offset)
    k = 32+np.rint(np.where(ok, offset, 0.)).astype(int)
    def sample(a, shift):
        return np.take_along_axis(a.reshape(n,3,65),(k+shift)[...,None], axis=2)[...,0]
    ok &= (sample(y, 6) > 129.) & (sample(u, -5) >= 128.) & (sample(u, -5)-sample(u, 6) >= 1.)
    support = ok[:,1] & (ok.sum(1) >= 2)
    good = ok & (abs(offset-offset[:,1,None]) <= 1.6)
    keep = support & (good.sum(1) >= 2)
    values = np.zeros(n)
    if keep.any():
        values[keep] = np.nanmedian(np.where(good,offset,np.nan)[keep], axis=1)
    return np.where(keep, 0, np.where(support, 6, 4)), values


def measure_bottom(planes, boxes, x, ref, slope, height, is_print):
    tr = shape.tr
    u = np.arange(-32., 33.) if is_print else -tr.rails.U
    y = np.zeros((len(x), 2))
    status = np.full(len(x), 2, np.int8)
    span = np.c_[np.full(len(x), 9.), np.full(len(x), .5*np.ptp(u))+5.]
    mid = np.c_[x, ref+.5*(u[0]+u[-1])]
    clear = (mid-span >= 0.).all(1) & (mid+span < [1919.,1079.]).all(1)
    status[clear] = 3
    if boxes is None:
        return y, status
    ix = np.flatnonzero(clear & ~tr.edges.footprint(mid, span, boxes))
    if not len(ix):
        return y, status
    cross = np.array([-4., 0., 4.]) if is_print else tr.rails.X
    d = np.c_[np.ones(len(ix)), slope[ix]]
    uv = np.c_[x[ix], ref[ix]][:,None,None]+d[:,None,None]*cross[None,:,None,None]
    raw = tr.strip(planes, uv+np.c_[u*0.,u])
    if is_print:
        reason, peak = print_edge(raw)
        status[ix] = reason
        y[ix,0] = ref[ix]+peak
    else:
        z = tr.rails.detector(raw, False, height[ix])
        status[ix] = np.select((z["valid"], z["dual"], z["found"] < 3), (0, 5, 4), default=6)
        y[ix] = ref[ix,None]-z["values"][:,[1,0]]
    return y, status


def capture(v, out, top, plan):
    name = v.name
    ii = np.flatnonzero(top["name"] == name)
    if not len(ii):
        return None
    g, c, _, _ = base.panel.setup(v, out)
    j, x, u = (top[k][ii] for k in ("frame", "x", "station"))
    require(np.array_equal(c.pts[j],top["pts"][ii]), "mismatched native clock")
    curves = coordinates(g, c, plan["instance"], j, x, u, v.w["metres"])
    h = curves[-1].y-curves[0].y
    lower = np.full((len(j),3), np.nan)
    state = np.ones((len(j),2), np.int8)
    masks = shape.edges.mask_data(v)
    seen = []
    for start, stop in shape.edges.intervals(np.isin(np.arange(len(c.pts)), j)):
        for t,planes,gate in frames(v.w, c.pts[start:stop]):
            k = start+t
            if k not in j:
                continue
            seen.append(k)
            boxes = shape.edges.occlusions(v, c, masks, k, gate)
            for part, r in enumerate(curves[2:]):
                take = (j == k) & r.valid & (h > 90.)
                if not take.any():
                    continue
                values, codes = measure_bottom(planes, boxes, x[take], r.y[take], r.slope[take], h[take], part == 0)
                state[take,part] = codes
                if part == 0:
                    lower[take,0] = values[:,0]
                else:
                    lower[take,1:] = values
    require(np.array_equal(np.unique(j),seen), "incomplete native bottom scan")
    clash = (state == 0).all(1) & (lower[:,1]-lower[:,0] < 3.)
    state[clash] = 7
    lower[state[:,0]!=0,0] = np.nan
    lower[state[:,1]!=0,1:] = np.nan
    return dict(index=ii, lower=lower, status=state, pts=c.pts[j])


def evidence(views, out, plan, workers):
    parent = out.parent/"rig_balance"
    top = arrays(parent/"sections.npz")
    path, receipt = out/"bottom.npz", out/"bottom.json"
    code = base.motion.local.source_key(limits, curve, coordinates, print_edge, measure_bottom, capture,
                                       shape.tr.rails.detector, shape.peak, shape.tr.strip)
    key = dict(parent=digest(parent/"gap.json"), source=digest(parent/"sections.npz"), code=code,
               instance=plan["instance"], order=REASONS)
    if receipt.exists():
        r = read(receipt)
        require(r["key"] == dict(key, order=list(REASONS)) and r["sha256"] == digest(path), "different bottom scans")
    else:
        with ThreadPoolExecutor(workers) as pool:
            groups = [p for p in pool.map(lambda v:capture(v, out, top, plan), views) if p is not None]
        data = {k:np.concatenate([p[k] for p in groups]) for k in groups[0]}
        order = np.argsort(data["index"])
        require(np.array_equal(data["index"][order], np.arange(len(top["x"]))), "missing source columns")
        base.house.save(path, **{k:v[order] for k,v in data.items()})
        save_json(receipt, dict(key=key, sha256=digest(path)))
    data = arrays(path)
    require(np.array_equal(data["pts"], top["pts"]), "unpaired source columns")
    upper = np.column_stack([top[k] for k in ("upper","joint","lower")])
    require(np.array_equal(np.isfinite(upper).all(1), top["reason"] == "ok"), "bad upper readings")
    return dict(top, y=np.column_stack((upper, data["lower"])), status=data["status"])


def junctions(job, out, models, cfg, plan, config):
    """Track the horizontal separation of the blue step and the lower grooves at their own heights."""
    path = out.parent/"joint_panel"/"scans"/(job.v.name+".npz")
    if not path.exists():
        return []
    data = arrays(path)
    require(np.array_equal(data["pts"], job.c.pts[data["idx"]]), "stale seam clock")
    seq = list(joins.measurements(data))
    if not seq:
        return []
    ch = job.chart
    frame = data["idx"]
    station = ch.plane.origin[0]-plan["seams_m"][cfg["cap_start"]]/ch.m
    require(cfg["cap_start"] == config["seam"], "inconsistent junction")
    coords = {"cap":0,"lower":5,"yellow":8}
    # All three observations come from separate transition detectors.
    observed = {k:np.array([r.get(k,np.nan) for r in seq])+data["uv"][:,i,0] for k,i in coords.items()}
    for mode, (theta, cam) in models.items():
        errors = {}
        for k,i in coords.items():
            if k == "cap":
                h = ch.g.board[5]+float(np.array([1.-ch.cut,ch.cut])@theta[:2])/(1000.*ch.m)
            else:
                h = np.ravel(config["heights_m"])[i-1]/ch.m
            def project(s):
                xyz = shape.surface(ch.g,np.array([[s,0.]]))
                xyz[:,2] = h
                p = cam.project(ch.g.core,frame,np.repeat(xyz,len(frame),axis=0))
                require(not p["status"].any(), "invalid seam projection")
                return p["uv"][:,0]
            pred = project(station)
            scale = (project(station-1.e-5)-project(station+1.e-5))/(2.e-5*ch.m*1000.)
            require(np.min(scale) > 0., "reversed seam")
            errors[k] = (observed[k]-pred)/scale
        for index, row in enumerate(seq):
            row.update(name=job.v.name,pg=job.v.pg)
            for a,b in (("lower","cap"),("yellow","lower")):
                v = errors[a][index]-errors[b][index]
                if np.isfinite(v):
                    row[mode+"_"+a+"_"+b] = v
    return seq


def verified(job, models, data):
    """Score actual positions and same-PTS gaps. No result is allowed to select new successful columns."""
    from ..session.ptz_panel_height import column
    take = data["name"] == job.v.name
    j,x,u,y = (data[k][take] for k in ("frame","x","station","y"))
    both = np.isfinite(y).all(1)
    if not len(j):
        return {},[],[]
    err = np.full((*y.shape,len(models)),np.nan)
    for k,(theta,cam) in enumerate(models.values()):
        for edge in range(len(EDGES)):
            mask = np.isfinite(y[:,edge])
            if not mask.any():
                continue
            pr,ok = column(job,edge,j[mask],x[mask],u[mask],cam,theta)
            require(ok.all(), "invalid height comparison")
            err[mask,edge,k] = y[mask,edge]-pr
    require(np.array_equal(np.isfinite(err),np.broadcast_to(np.isfinite(y)[:,:,None],err.shape)),
            "lost original evidence")
    checks = {}
    for k,edge in enumerate(EDGES):
        mask = np.isfinite(y[:,k])
        if mask.any():
            checks["native_"+edge] = err[mask,k]
            for side in (0,5):
                idx = mask & (data["side"][take] == side)
                if idx.any():
                    checks["native_"+edge+("_left" if side==0 else "_right")] = err[idx,k]
    for lo,hi,key in [(0,1,"blue"),(1,2,"white_top"),(0,2,"gap"),(2,3,"ad_height"),
                      (3,4,"white_base"),(4,5,"yellow"),(0,5,"wall"),(3,5,"floor_gap")]:
        mask = np.isfinite(y[:,lo]+y[:,hi])
        if mask.any():
            checks["native_"+key] = err[mask,hi]-err[mask,lo]
        if both.any():
            checks["six_"+key] = err[both,hi]-err[both,lo]
    summaries = []
    for s in np.unique(data["side"][take][both]):
        use = both & (data["side"][take] == s)
        row = dict(name=job.v.name,side=int(s),n=int(use.sum()),frames=len(np.unique(j[use])))
        for k,mode in enumerate(models):
            row.update({mode+"_"+edge:np.median(err[use,t,k]) for t,edge in enumerate(EDGES)})
        summaries.append(row)
    pairs = []
    for index in np.unique(j):
        left,right = [np.flatnonzero((j == index) & np.isfinite(y[:,0]+y[:,2]) &
                                     (data["side"][take] == s)) for s in (0,5)]
        if min(len(left),len(right)) < 2:
            continue
        row = dict(name=job.v.name,frame=int(index),pts=int(job.c.pts[index]),left=len(left),right=len(right))
        for a,b,k in ((0,2,"gap"),(2,3,"print"),(0,5,"wall"),(3,5,"base")):
            group = [t[np.isfinite(y[t,a]+y[t,b])] for t in (left,right)]
            if min(map(len,group)) < 2:
                continue
            l,r = [np.median(err[t,b]-err[t,a],axis=0) for t in group]
            row.update({m+"_"+k:v for m,v in zip(models,l-r)})
        pairs.append(row)
    return checks,summaries,pairs


def clock(v, g, cm, control, chart, models, plan):
    """Continuous native and inter-exposure probes for the camera, print and cap separately."""
    from ..session.ptz_panel_height import surface, edge_xyz
    times = np.sort(np.r_[cm.time,(cm.time[:-1]+cm.time[1:])*.5])
    j = np.arange(len(times))//2
    info = dict(name=v.name,pg=v.pg,mount=v.mount,
                **{k:int(control[k]) for k in ("frames","middle","rows","added")})
    require(len(cm.pts)==info["frames"]==1+info["middle"], "changed clock")
    plane = chart.plane
    qr = plane.local(shape.path(g,plan["instance"],plan["frame"]))[:2,0]
    sz = plane.coords(np.array([[u,y] for u in (0.,*qr,.5,1.) for y in (0.,.5,1.)]))
    for name,points in (("camera",control["xyz"][j]),("panel",shape.surface(g,sz)),
                        ("cap",edge_xyz(chart,0,np.linspace(chart.cut,1.,8),np.zeros(8)))):
        if name == "camera":
            sample, target = j,points
            tick, ok = np.arange(len(j)),np.ones(len(j),bool)
        else:
            tick = np.repeat(np.arange(len(j)),len(points))
            sample,target = j[tick],np.tile(points,(len(j),1))
        p = cm.project(g.core,sample,target,times=times[tick])
        if name == "camera":
            require(not p["status"].any(), "invalid camera controls")
        else:
            ok = (p["status"]==0)&(p["uv"]>=0.).all(1)&(p["uv"]<[1920.,1080.]).all(1)
            if name == "panel":
                info["visible"] = len(np.unique(tick[ok & (tick%2==0)]))
                info["visible_mid"] = len(np.unique(tick[ok & (tick%2==1)]))
        if not ok.any():
            continue
        for mode,(theta,c) in models.items():
            require(np.array_equal(c.pts,control["pts"]) and np.array_equal(c.time,cm.time),"changed PTS")
            if name == "camera":
                moved = target
            else:
                xyz = surface(chart,sz,theta) if name == "panel" else edge_xyz(
                    chart,0,np.linspace(chart.cut,1.,8),theta)
                moved = xyz[np.flatnonzero(ok)%len(points)]
            q = c.project(g.core,sample[ok],moved,times=times[tick[ok]])
            require(not q["status"].any() and np.isfinite(q["uv"]).all(),"lost temporal support")
            delta = np.linalg.norm(q["uv"]-p["uv"][ok],axis=1)
            for t,suffix in enumerate(("", "_mid")):
                info[mode+"_"+name+suffix] = delta[tick[ok]%2==t].max(initial=0.)
    return info


def raw_scores(v, out, g, c, cm, ctx, models, cfg, active):
    from ..session import ptz_panel_height as fit
    panel = base.panel
    label = ctx.plan["instance"]
    total, checks = 0, {}
    for batch,gf,a,st in base.house.packets(v,g,c):
        gf.core.motion_projection_threads = 1
        total += len(st)
        r = base.sample(gf,c,a,st,batch,v.w["metres"],v.settings["house"])
        ch = fit.chart(gf,v.w["metres"],ctx.plan,cfg)
        part = r.partitions = fit.tagged(ch,r,batch)
        if not active:
            require(not (len(part.c)+len(part.p)), ("unfitted board region",v.name))
        def direct(theta, cam):
            xyz, _ = fit.moved(r,theta)
            pr = cam.project(gf.core,r.j,xyz)
            require(not pr["status"].any(), "lost original input")
            delta = r.uv-pr["uv"]
            return np.where(r.fixed,np.linalg.norm(delta,axis=1),np.sum(delta*r.n,axis=1))
        errors = np.column_stack([direct(*m) for m in models.values()])
        if len(part.p):
            _,kind = panel.locations(gf,r.pid[part.p],st[part.p],ctx.plan)
            key = "source" if batch=="current" else batch
            values = errors[part.p]
            checks[key] = values
            for k in np.unique(kind):
                checks[key+"_"+k] = values[kind==k]
            qr = np.char.startswith(kind,"qr_")
            if qr.any():
                checks[key+"_qr"] = values[qr]
        if len(part.c):
            checks["local_cap_"+batch] = errors[part.c]
        if batch != "current":
            checks["archive_all"] = errors.astype(np.float32)
            continue
        if active:
            labels = np.array([p["label"] for p in gf.paths.values()])[r.pid]
            for k in np.unique(labels[r.group==0]):
                use = labels == k
                checks["line_"+k] = errors[use].astype(np.float32)
            for lab in ("board.top","board.bottom"):
                if np.any(labels==lab):
                    checks[lab] = errors[labels==lab].astype(np.float32)
        other = np.ones(len(st),bool)
        other[part.p] = False
        for i,key in enumerate(("ice","rail","other_print")):
            mask = other & (r.group==i)
            if mask.any():
                checks[key] = errors[mask].astype(np.float32)
    file = out.parent/"panel"/"native"/(v.name+"_"+label+".npz")
    if file.exists():
        r = panel.transects(v,g,c,cm,arrays(file),ctx.plan,ctx.config)
        if r is not None:
            require(active,"missing measured panel")
            ch = fit.chart(g,v.w["metres"],ctx.plan,cfg)
            reference = panel.project(r,cm,np.zeros(len(panel.PARAMS)))
            values = []
            for theta,cam in models.values():
                p = cam.project(g.core,r.j,fit.surface(ch,r.sz,theta))
                require(not p["status"].any(), "lost upright reference")
                values.append(r.error+np.sum((reference-p["uv"])*r.n,axis=1))
            y = np.column_stack(values)
            for key in np.unique(r.part):
                ix = np.flatnonzero(r.part == key)
                checks["cut_"+key] = y[ix]
                if key not in panel.VERTICAL:
                    continue
                change = []
                for j in np.unique(r.j[ix]):
                    t = ix[r.j[ix]==j]
                    h = r.uv[t,1]
                    span = np.ptp(h)
                    slope = shape.tr.slope(h,y[t],.48*span)
                    require(slope is not None,"lost raw vertical extent")
                    change.append(span*slope)
                checks["drift_"+key] = np.asarray(change)
    return total,checks


def outside(job, models):
    """Keep independent vertical edges at their own measured sensor rows as the print rotates."""
    from ..session.ptz_panel_height import station, surface
    for feature, rows, _ in base.outlines(job, [job.parent]):
        _, world, _ = base.image.vertical(job.g,feature)
        applies = feature.partition(".")[0] == job.chart.label
        if applies:
            sz = station(job.chart,world)
        j = np.array([r["frame"] for r in rows])
        y = np.array([r["y"] for r in rows])
        x = np.array([r["x"] for r in rows])
        values = []
        for theta,cam in models.values():
            a,b = surface(job.chart,sz,theta) if applies else world
            u = np.full(len(j),.5)
            for _ in range(4):
                p = cam.project(job.g.core,j,a+u[:,None]*(b-a),jac=True)
                require(not p["status"].any(), "lost exterior")
                u += (y-p["uv"][:,1])/(p["jacobian_xyz"][:,1]@(b-a))
            require(np.max(abs(y-p["uv"][:,1]))<.001, "bad exterior inversion")
            values.append(x-p["uv"][:,0])
        yield "outside_"+feature,np.column_stack(values)


def replay(v, out, job, models, ctx, cfg, data, prior):
    from ..session.ptz_panel_height import baseline, chart, MODES
    if job is None:
        g,c,cm,b = base.panel.setup(v,out)
        ch = chart(g,v.w["metres"],ctx.plan,cfg)
        ref = np.array(cfg["reference_mm"],float)
        models = dict(working=(ref,c),adaptive=(ref,baseline(v,g,c,cm,out,ctx)))
    else:
        g,c,cm,b,ch = job.g,job.c,job.cm,job.clock,job.chart
    g.core.motion_projection_threads = 1
    info = clock(v,g,cm,b,ch,models,ctx.plan)
    for k,old in (("camera","px"),("camera_mid","mid"),("panel","panel"),("panel_mid","panel_mid")):
        if prior.get("adaptive_"+old):
            require(abs(info["adaptive_"+k]-float(prior["adaptive_"+old])) < 1.e-5,
                    ("different parent camera",v.name,k))
    total, checks = raw_scores(v,out,g,c,cm,ctx,models,cfg,job is not None)
    require(total==info["rows"] and all(info[k]==int(prior[k]) for k in
            ("frames","middle","visible","visible_mid","rows","added")), ("incomplete clock",v.name))
    seams,sections,pairs = [],[],[]
    info["active"] = int(job is not None)
    if job is None:
        require(not (info["visible"] or info["visible_mid"]), ("visible panel omitted",v.name))
        idx = [0 if m in ("working","surveyed") else 1 for m in MODES]
        checks = {k:a[:,idx] for k,a in checks.items()}
        for k,val in list(info.items()):
            if k.startswith("adaptive_"):
                suffix = k[len("adaptive"):]
                info.update({m+suffix:info["working"+suffix] if i==0 else val for i,m in zip(idx,MODES)})
    else:
        require(tuple(models)==MODES,"reordered trials")
        more,sections,pairs = verified(job,models,data)
        checks.update(more)
        checks.update(outside(job,models))
        if hasattr(job,"stripe"):
            checks.update(stripe_scores(job.stripe,models))
        seams = junctions(job,out,models,cfg,ctx.plan,ctx.config)
    return info,checks,(sections,seams,pairs)


def metrics(tested, modes):
    for attr in ("all","active","mount","pg","name"):
        groups = defaultdict(list)
        for info,scores,_ in tested:
            if attr == "active" and not info["active"]:
                continue
            key = info[attr] if attr not in ("all","active") else attr
            groups[key].append(scores)
        for group,seq in sorted(groups.items()):
            for target in sorted(set().union(*seq)):
                arr = np.vstack([s[target] for s in seq if target in s])
                yield base.score(dict(group=group,target=target),arr,modes)


def stripe_readings(job, cur, cfg, path):
    """Independently scan the entire cut on a 32 px grid, with a fresh two-flank test."""
    from . import ptz_material_audit as material
    from ..session import ptz_focal_transfer as source
    labels = np.array([p["label"] for p in job.g.paths.values()])
    ids = np.flatnonzero(labels==cfg["label"])
    require(len(ids)==1,"ambiguous stripe")
    pid = int(ids[0])
    take = np.flatnonzero(cur.pid==pid)
    old = source.subset(cur,take)
    require(len(take)>0,"missing historical stripe")
    signal = source.image.stripe_signal(job.v,job.c,old)
    z = material.broad(job.v,job.g,job.c,{i:{pid} for i in range(len(job.c.pts))})
    valid = base.image.stripe_support(z)
    require(valid.any(),"no stable two-flank observations")
    t = z[valid]
    a = dict(frame=t[:,0].astype(int),path=t[:,1].astype(int),uv=t[:,[3,5]],weight=np.ones(len(t)),
             fixed=np.zeros(len(t),bool),keep=np.ones(len(t),bool))
    new = base.sample(job.g,job.c,a,t[:,2],"stripe",job.m,job.v.settings["house"])
    add = distinct(old,new,cfg["duplicate_px"])
    base.house.save(path,scans=z,valid=valid,pts=job.c.pts[z[:,0].astype(int)],fresh=add,
                    prior=old.uv,prior_frame=old.j,prior_pts=job.c.pts[old.j],signal=signal,
                    label=cfg["label"],source=job.v.w["source_sha256"])
    return SimpleNamespace(old=old,new=new,take=take,signal=signal,add=add,verified=signal[:,1]>0.)


def distinct(old,new,radius):
    from scipy.spatial import cKDTree
    require(0.<radius<32.,"unsupported coincidence radius")
    tree = cKDTree(np.c_[old.j*4096.,old.uv])
    distance = tree.query(np.c_[new.j*4096.,new.uv])[0]
    return distance>=radius


def stripe_scores(proof,models):
    cameras = [m[1] for m in models.values()]
    old = base.residuals(proof.old,cameras)
    new = base.residuals(proof.new,cameras)*np.sign(proof.new.n[:,1,None])
    entries = {"stripe_verified":old[proof.verified],"stripe_grid":new}
    for i,name in enumerate(("left","middle","right")):
        mask = proof.new.uv[:,0]//640 == i
        if mask.any():
            entries["stripe_grid_"+name] = new[mask]
    return entries
