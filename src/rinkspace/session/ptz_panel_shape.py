"""Frozen-camera comparison of a panel, its internal print and its opposite installation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ptz_convergence as base, ptz_house_fit as house, ptz_house_local as local
from . import ptz_transverse as previous
from ..review import ptz_panel_shape as im
from ..review.ptz_audit import save_json
from ..review.ptz_geometry import field
from ..review.ptz_inputs import digest, read, require
from ..review.ptz_replay import arrays
from ..review.ptz_report import csv_file


def collect(v, plan, out):
    g,c = field(v.w),v.camera()
    g.core.motion_projection_threads = 1
    results = {}
    for label,stride in ((plan["instance"],1),(plan["twin"],plan["twin_stride"])):
        valid = im.visibility(g,c,im.Plane.create(g,label),plan["min_span_px"])
        idx = im.select(valid,stride)
        row = dict(name=v.name,pg=v.pg,mount=v.mount,panel=label,frames=len(c.pts),
                   left=int(valid[:,0].sum()),right=int(valid[:,1].sum()),
                   visible=int(valid.any(1).sum()),selected=len(idx))
        results[label] = row
        if not len(idx):
            continue
        file = out/"native"/(v.name+"_"+label+".npz")
        key = dict(camera=v.camera_sha,field=v.w["field"],mask=v.w["mask_sha256"],source=v.w["source_sha256"],
                   label=label,idx=idx,pts=c.pts[idx],config=str(plan),
                   code=local.source_key(im.Plane,im.path,im.surface,im.screen,im.visibility,im.select,
                                         im.sections,im.geometry,im.sample,im.words,im.capture,im.frames,
                                         im.locate,im.edges.occlusions,im.edges.footprint))
        if not file.exists():
            house.save(file,**key,**im.capture(v,g,c,plan,label,idx))
        data = arrays(file)
        require(all(np.array_equal(data[k],val) for k,val in key.items()), "changed panel input")
        row["profiles"] = int(data["safe"].sum())
        row["sha256"] = digest(file)
    return list(results.values())


def signals(v,g,c,cm,plan,label,data):
    """Direct profile detections. Keep failed groups, per-shot temporal support and camera deltas."""
    metres = v.w["metres"]
    plane = im.Plane.create(g,label)
    pattern = im.sections(g,plane,label,plan,metres)
    groups,sz,dim,_,codes = pattern
    require(np.array_equal(codes,data["groups"]) and np.array_equal(sz,data["sz"]), "changed panel schedule")
    idx = data["idx"]
    xy = plane.local(sz)
    a = np.arange(len(dim))
    uv,sl,sc,_ = im.geometry(g,c,pattern,idx,metres)
    delta,colour = im.read_sections(data,pattern,sc,plan)
    ref = im.screen(g,cm,sz,idx)
    hit = np.isfinite(delta)|np.isfinite(colour)
    require(not ref["status"][hit].any(), "lost measured point")
    move = uv-ref["uv"]
    correction = move[:,a,dim]-sl*move[:,a,1-dim]
    pitch = np.where(hit,sc[:,a,dim],np.nan)
    other = sc[:,a,1-dim]/pitch
    normal = sc[:,:,2]/pitch
    prev,after = np.maximum(0,idx-1),np.minimum(len(c.pts)-1,idx+1)
    dx = im.screen(g,c,sz,after)["uv"][:,:,0]-im.screen(g,c,sz,prev)["uv"][:,:,0]
    velocity = dx/np.maximum(1,after-prev)[:,None]
    records,cuts,text = [],[],[]
    for key,sub in groups.items():
        horizontal = dim[sub.start] == 1
        across = xy[sub,1-int(horizontal)]
        if key == "neighbour":
            across = im.Plane.create(g,plan["neighbour"]).local(sz[sub])[:,1]
        span,count = (140.,10) if horizontal else (70.,9)
        if key.startswith("qr_") or key in plan["silhouettes"]:
            span,count = (36.,8)
        if key in plan["seams_m"]:
            span,count = (54.,6)
        for i,j in enumerate(idx):
            row = dict(frame=int(j),pts=int(c.pts[j]),feature=key,safe=int(data["safe"][i,sub].sum()),
                       found=int(np.isfinite(delta[i,sub]).sum()))
            records.append(row)
            if row["found"] < count:
                continue
            pos = uv[i,sub,1-int(horizontal)]
            raw = delta[i,sub]
            offset = raw+correction[i,sub]
            mm = offset/pitch[i,sub]
            output = im.statistics(pos,across,offset,mm,span,count)
            if output is None:
                continue
            stats,good = output
            t = sub.start+good
            if key in plan["seams_m"] and len(across)==10 and min(sum(good<5),sum(good>=5)) < 3:
                continue
            row.update(stats)
            row.update(x=np.median(uv[i,t,0]),y=np.median(uv[i,t,1]),speed=np.median(velocity[i,t]),
                       pitch=np.median(pitch[i,t]),normal=np.median(normal[i,t]),u=np.median(xy[t,0]))
            row["registered"] = im.tr.slope(pos[good],raw[good],.48*stats["span"])*1000.
            if key in ("left","right"):
                z = colour[i,sub]+correction[i,sub]
                both = np.intersect1d(good,np.flatnonzero(np.isfinite(z)))
                if len(both) >= count and np.ptp(pos[both]) >= span:
                    slope = im.tr.slope(pos[both],np.column_stack([offset[both],z[both]]),.48*np.ptp(pos[both]))
                    if slope is not None:
                        row.update(y_slope=1000.*slope[0],cb_slope=1000.*slope[1],
                                   cb_difference=np.median(z[both]-offset[both]),colour_n=len(both))
            if key in ("left","right","top","bottom","qr_left","qr_right"):
                for r,h in zip(good,t):
                    cuts.append([j,codes[h],h,*xy[h],*sc[i,h,:2],offset[r],mm[r]])
    for k,(word,vertices,_) in enumerate(im.words(g,label,plan)):
        centre = .5*(vertices.min(0)+vertices.max(0))
        z = np.array([centre, centre+[.00001,0.]])
        p = im.screen(g,c,z,idx,True)
        q = im.screen(g,cm,z,idx)
        axes = np.array([(im.surface(g,z)[0]-im.surface(g,z)[1])/.00001,[0.,0.,-1.]])
        jac = p["jacobian_xyz"][:,0]@axes.T/(1000.*metres)
        local_xy = plane.local(centre)
        for i,j in enumerate(idx):
            dx0,dy0,ncc,margin,contrast,ok,height = data["words"][i,k]
            if ok != 1 or ncc < .68 or margin < .10 or height < 14. or np.linalg.cond(jac[i]) > 6.:
                continue
            require(not p["status"][i,0] and not q["status"][i,0], "lost print")
            delta_px = [dx0,dy0]+(p["uv"][i,0]-q["uv"][i,0])
            shift = np.linalg.solve(jac[i],delta_px)
            text.append(dict(frame=int(j),pts=int(c.pts[j]),feature=word,ncc=ncc,margin=margin,
                             u=local_xy[0],v=local_xy[1],dx=delta_px[0],dy=delta_px[1],
                             right_mm=shift[0],down_mm=shift[1]))
    info = dict(name=v.name,pg=v.pg,mount=v.mount,panel=label)
    return [dict(info,**r) for r in records],[dict(info,**r) for r in text],np.asarray(cuts).reshape(-1,9)


def broadcast(views,root,plan,out):
    """Additional native windows, using their existing resection and frame masks only."""
    from types import SimpleNamespace

    from ..review import ptz_house_corners as corners
    from ..review.ptz_inputs import Camera
    from ..storage import AssetStore

    cfg = read(root/"ptz_ice_corners.json")
    extra = read(root/"ptz_edge_motion.json")
    label = plan["instance"]
    media = (AssetStore(Path.cwd()).data/"events"/root.name/"media"/"originals").resolve()
    source = (media/cfg["source"]).resolve()
    require(source.parent == media and digest(source) == cfg["sha256"], "different broadcast")
    excluded = corners.ranges(root,{v.pg for v in views},cfg)
    clips = cfg["windows"]+[w for w in extra["windows"] if w["print"]=="reference"]
    rows = []
    for w in clips:
        name,mount = str(w["anchor"]),w["mount"]
        old = out.parent/"arc_scale"/"broadcast"/(name+".npz")
        if not old.exists():
            continue
        v = next(v for v in views if v.name == cfg["mounts"][mount][0])
        g = field(v.w)
        g.core.motion_projection_threads = 1
        m = v.w["metres"]
        src = out.parent/"corners"/"result"/old.name
        if not src.exists():
            src = out.parent/"edge_motion"/"broadcast"/old.name
        pts = corners.unused(w,cfg,excluded)
        excluded.append([w["first"],w["last"]+cfg["step"]])
        a = arrays(src)
        require(digest(src)==str(arrays(old)["camera"]) and np.array_equal(pts,a["pts"])
                and v.mount==mount and np.array_equal(v.camera().rig,a["rig"]), "changed broadcast camera")
        t = (pts-pts[0])*(cfg["tb"][0]/cfg["tb"][1])
        c = Camera(pts,a["rig"],a["ctrl"],t,-2*t[1],t[1])
        p = im.Plane.create(g,label)
        idx = im.select(im.visibility(g,c,p,plan["min_span_px"]),1)
        if not len(idx):
            rows.append(dict(name=name,mount=mount,frames=len(pts),selected=0))
            continue
        path = out/"native"/("clip_"+name+".npz")
        key = dict(pts=pts[idx],idx=idx,config=str(plan),camera=digest(src),mask=str(w["exclude"]+cfg["hud"]),
                   code=local.source_key(broadcast,im.sections,im.geometry,im.sample,im.Plane,im.screen,
                                         im.surface,im.path,corners.decode,im.edges.footprint))
        if not path.exists():
            pattern = im.sections(g,p,label,plan,m)
            _,sz,dim,_,codes = pattern
            uv,sl,_,valid = im.geometry(g,c,pattern,idx,m)
            native = corners.decode(source,pts[idx],cfg["tb"],cfg["duration"])
            readings = [im.sample([image],w["exclude"]+cfg["hud"],uv[i],sl[i],valid[i],dim,0)
                        for i,image in enumerate(native)]
            raw,_,safe = map(np.stack,zip(*readings))
            house.save(path,**key,raw=raw,safe=safe,sz=sz,groups=codes)
        data = arrays(path)
        require(all(np.array_equal(data[k],val) for k,val in key.items()), "changed broadcast profiles")
        # Broadcast clips contribute direct luma scans only.
        data.update(chroma=np.zeros((len(idx),34,2,65),np.uint8),
                    words=np.full((len(idx),len(plan["words"]),7),np.nan))
        ref = SimpleNamespace(pg="broadcast",mount=mount,name=name,w=v.w)
        records,_,_ = signals(ref,g,c,c,plan,label,data)
        rows.append(dict(name=name,mount=mount,frames=len(pts),selected=len(idx),sha256=digest(path)))
        yield from records
    csv_file(out/"clips.csv",rows)


MODES = ("control","rigid","uniform","taper","local","depth")


def bracket(x,left,right):
    """Interpolate between two measured locations. Do not extrapolate beyond the panel."""
    return np.clip((x-left)/(right-left),0.,1.)


def infer(plane,m,parts,records,frame):
    """Fit installation from the four sides. Estimate shear only from the outside uprights."""
    from scipy.optimize import least_squares

    size = plane.size(m)
    height = size[1]
    centre = plane.coords(np.array([.5,.5]))
    rows = []
    for cuts in parts:
        for code in range(4):
            a = cuts[cuts[:,1] == code]
            if not len(a):
                continue
            _,inv,n = np.unique(a[:,0],return_inverse=True,return_counts=True)
            xy = (centre-plane.coords(a[:,3:5]))*m*1000.
            dx,dy = a[:,5:7].T
            turn = (dx*xy[:,1]-dy*xy[:,0])/height
            w = 1./np.sqrt(len(n)*n[inv])
            rows.extend(np.c_[dx,dy,turn,a[:,7],w])
    z = np.asarray(rows)
    require(len(z)>3 and np.linalg.matrix_rank(z[:,:3])==3, "incomplete panel evidence")

    def cost(d):
        r = z[:,:3]@d-z[:,3]
        return z[:,4]*r*np.sqrt(2./(np.hypot(1.,r/2.)+1.))

    fit = least_squares(cost,np.zeros(3))
    require(fit.success,"panel rigid fit")
    left,right = np.sort(plane.local(frame)[:,0])[[0,-1]]
    require(0 < left < right < 1, "interior bracket")
    result = dict(width_mm=size[0],height_mm=height,rigid=fit.x.tolist(),bracket=[left,right])
    for key in ("left","right"):
        by_shot = {}
        for r in records:
            if r["feature"]==key and "full_mm" in r and abs(r["normal"])>.1:
                by_shot.setdefault(r["name"],[]).append([r["full_mm"],r["full_mm"]/r["normal"]])
        require(len(by_shot)>=2, "insufficient views")
        result[key] = np.median([np.median(q,axis=0) for q in by_shot.values()],axis=0).tolist()
    return result


def movement(plane,sz,m,model,mode):
    """Unrolled right/down and inward-normal displacements in millimetres."""
    u,v = plane.local(sz).T
    zero = np.zeros(len(u))
    if mode == "control":
        return np.zeros((len(u),3))
    if mode == "rigid":
        x,y = (plane.coords(np.array([.5,.5]))-sz).T*m*1000.
        dx,dy,k = model["rigid"]
        a = k/model["height_mm"]
        return np.c_[dx+(np.cos(a)-1)*x+np.sin(a)*y,dy-np.sin(a)*x+(np.cos(a)-1)*y,zero]
    require(mode in MODES,"unknown deformation")
    t = {"uniform":zero+.5,"taper":u}.get(mode,bracket(u,*model["bracket"]))
    axis = int(mode=="depth")
    lift = (v-.5)*((1.-t)*model["left"][axis]+t*model["right"][axis])
    return np.c_[zero,zero,lift] if axis else np.c_[lift,zero,zero]


def displaced(g,plane,sz,m,model,mode):
    right,down,out = movement(plane,sz,m,model,mode).T/(1000.*m)
    p = im.surface(g,sz-np.c_[right,down])
    if mode=="depth":
        d = np.array([1.e-5,0.])
        v = (im.surface(g,sz-d)-im.surface(g,sz+d))/2.e-5
        p += np.cross([0.,0.,-1.],v)*out[:,None]
    return p


def summary(info,group,values):
    a = np.abs(values)
    require(np.isfinite(a).all() and a.shape[1]==len(MODES), "invalid panel residuals")
    row = dict(info,target=group,n=len(a))
    for mode,med,p95 in zip(MODES,np.median(a,axis=0),np.percentile(a,95,axis=0)):
        row[mode+"_median"],row[mode+"_p95"] = med,p95
    return row


def check_native(v,g,c,cm,plan,cuts,model):
    """Reproject to the same transect. Do not re-detect or remove any cut during comparison."""
    label,m = plan["instance"],v.w["metres"]
    plane = im.Plane.create(g,label)
    pattern = im.sections(g,plane,label,plan,m)
    sections,sz,dim,_,_ = pattern
    idx,inv = np.unique(cuts[:,0].astype(int),return_inverse=True)
    h = cuts[:,2].astype(int)
    _,slope,_,_ = im.geometry(g,c,pattern,idx,m)
    normals = np.empty((len(cuts),2))
    normals[np.arange(len(cuts)),dim[h]] = 1.
    normals[np.arange(len(cuts)),1-dim[h]] = -slope[inv,h]
    projection = []
    for mode in MODES:
        p = displaced(g,plane,sz,m,model,mode)
        q = cm.project(g.core,idx[inv],p[h])
        require(not q["status"].any(),"lost panel cut")
        projection.append(np.sum(q["uv"]*normals,axis=1))
    change = np.column_stack(projection)
    delta = cuts[:,7,None]+change[:,:1]-change
    scores = {}
    uv = im.screen(g,c,sz,idx)["uv"]
    for i,key in enumerate(sections):
        take = cuts[:,1]==i
        if not take.any():
            continue
        scores["cut_"+key] = delta[take]
        if key in ("left","right","qr_left","qr_right"):
            end = []
            for frame in np.unique(inv[take]):
                mask = take & (inv==frame)
                y = uv[frame,h[mask],1]
                span = np.ptp(y)
                slope = im.tr.slope(y,delta[mask],.48*span)
                require(slope is not None,"lost slope support")
                end.append(span*slope)
            scores["drift_"+key] = np.array(end)
    return scores


def source(v,g,c,cm,plan,model):
    """Check all current rows for the instance, holding path identity, stations and clocks fixed."""
    from ..review import ptz_material_audit as material
    _,_,a,st = next(house.packets(v,g,c))
    label,m = plan["instance"],v.w["metres"]
    plane = im.Plane.create(g,label)
    ids = np.array([k.split("::")[0].split("/")[-1] == label for k in g.keys])
    ix = np.flatnonzero(ids[a["path"]])
    if not len(ix):
        return {}
    pid,j = a["path"][ix],a["frame"][ix]
    sz = np.empty((len(ix),2))
    name = np.empty(len(ix),dtype="U10")
    for k in np.unique(pid):
        name0 = g.keys[k]
        path = g.paths[name0]
        take = pid==k
        vertices = np.asarray(path["vertices"])
        for d in range(2):
            sz[take,d] = np.interp(st[ix[take]],path["knots"],vertices[:,d])
        family = name0.split(".")[-1]
        name[take] = ("qr" if name0.endswith("."+plan["frame"].split(".")[-1]) else
                      "letters" if ".print." in name0 else family.split("_")[0])
    _,n,_,xyz,status = material.geometry(g,c,pid,st[ix],j)
    require(not status.any(), "lost source panel")
    results = {}
    for prefix,cam in (("source",cm),("registered",c)):
        errors = []
        for mode in MODES:
            points = xyz if mode=="control" else displaced(g,plane,sz,m,model,mode)
            q = cam.project(g.core,j,points)
            require(not q["status"].any(),"lost trial panel")
            d = a["uv"][ix]-q["uv"]
            errors.append(np.where(a["fixed"][ix],np.linalg.norm(d,axis=1),np.sum(n*d,axis=1)))
        z = np.column_stack(errors)
        results[prefix] = z
        for group in np.unique(name):
            results[prefix+"_"+group] = z[name==group]
    return results


def clock(v,g,c,cm,plan,model):
    """Check corners and centre of the changed panel at native times and in-shot midpoints."""
    times = np.sort(np.r_[c.time,.5*(c.time[:-1]+c.time[1:])])
    j = np.arange(len(times))//2
    require(np.array_equal(c.pts,cm.pts) and np.array_equal(c.time,cm.time), "changed panel clock")
    plane = im.Plane.create(g,plan["instance"])
    sz = plane.coords(np.array([[x,y] for x in (0.,.5,1.) for y in (0.,.5,1.)]))
    row = dict(name=v.name,pg=v.pg,mount=v.mount,frames=len(c.pts),middle=len(c.pts)-1)
    points = im.surface(g,sz)
    q = cm.project(g.core,np.repeat(j,len(sz)),np.tile(points,(len(j),1)),times=np.repeat(times,len(sz)))
    take = (q["status"]==0) & (q["uv"]>=0.).all(1) & (q["uv"]<[1920.,1080.]).all(1)
    it,ip = np.where(take.reshape(len(times),len(sz)))
    for index,label in enumerate(("native","mid")):
        row[label] = len(np.unique(it[it%2==index]))
    if len(it):
        for mode in MODES[1:]:
            p = displaced(g,plane,sz,v.w["metres"],model,mode)
            test = cm.project(g.core,j[it],p[ip],times=times[it])
            require(not test["status"].any(), "lost visible panel probe")
            d = np.linalg.norm(test["uv"]-q["uv"][take],axis=1)
            require(np.isfinite(d).all(), "nonfinite probe")
            for index,label in enumerate(("native","mid")):
                row[mode+"_"+label] = d[it%2==index].max(initial=0.)
    return row


def execute(views,plan,root,out,workers):
    def setup(v):
        g,c = field(v.w),v.camera()
        g.core.motion_projection_threads = 1
        b = arrays(out.parent/"convergence"/"conditioned"/(v.name+".npz"))
        return g,c,base.adjusted(c,v.w["metres"],b,np.zeros(4))

    def scan(v):
        cov = collect(v,plan,out)
        edges,letters = [],[]
        active = np.empty((0,9))
        if any(r["selected"] for r in cov):
            g,c,cm = setup(v)
            for r in cov:
                if not r["selected"]:
                    continue
                label = r["panel"]
                data = arrays(out/"native"/(v.name+"_"+label+".npz"))
                x,y,z = signals(v,g,c,cm,plan,label,data)
                edges.extend(x)
                letters.extend(y)
                if label == plan["instance"]:
                    active = z
        return cov,edges,letters,active

    with ThreadPoolExecutor(workers) as pool:
        result = list(pool.map(scan,views))
    coverage,edges,letters = [[r for w in result for r in w[t]] for t in range(3)]
    cuts = {v.name:w[-1] for v,w in zip(views,result)}
    for name,rows in (("coverage",coverage),("edges",edges),("letters",letters)):
        csv_file(out/(name+".csv"),rows)
    label = plan["instance"]
    g = field(views[0].w)
    selected = [r for r in edges if r["panel"]==label]
    model = infer(im.Plane.create(g,label),views[0].w["metres"],list(cuts.values()),selected,im.path(g,label,plan["frame"]))
    print("panel diagnostic",model,flush=True)

    def check(v):
        g,c,cm = setup(v)
        measurements = source(v,g,c,cm,plan,model)
        if len(cuts[v.name]):
            measurements.update(check_native(v,g,c,cm,plan,cuts[v.name],model))
        return clock(v,g,c,cm,plan,model),measurements

    with ThreadPoolExecutor(workers) as pool:
        tested = list(pool.map(check,views))
    csv_file(out/"clock.csv",[r[0] for r in tested])
    items = []
    for group in ["all"]+sorted({v.pg for v in views}|{v.mount for v in views}|set(cuts)):
        sub = [r for r in tested if group in ("all",r[0]["pg"],r[0]["mount"],r[0]["name"])]
        for target in sorted(set().union(*(set(s) for _,s in sub))):
            values = np.vstack([s[target] for _,s in sub if target in s])
            items.append(summary(dict(group=group),target,values))
    csv_file(out/"metrics.csv",items)
    clips = list(broadcast(views,root,plan,out))
    csv_file(out/"broadcast.csv",clips)
    csv_file(out/"matched.csv",list(matched(edges,plan)))
    csv_file(out/"pairs.csv",list(simultaneous(edges+clips,letters)))
    counts = dict(shots=len(views),programmes=len({v.pg for v in views}),frames=sum(r[0]["frames"] for r in tested),
                  middle=sum(r[0]["middle"] for r in tested),letters=len(letters),
                  source=sum(len(s.get("source",[])) for _,s in tested))
    for key in ("instance","twin"):
        counts[key] = sum(r["selected"] for r in coverage if r["panel"]==plan[key])
    return dict(model=model,totals=counts)


def matched(records,plan):
    """Match two installations on view scale and signed motion before looking at the residual."""
    for feature in ["left","right","qr_left","qr_right",*plan["silhouettes"]]:
        sides = [[r for r in records if "mm" in r and r["panel"]==label and r["feature"]==feature]
                 for label in (plan["instance"],plan["twin"])]
        if not all(sides):
            continue

        def vector(key):
            x,y = [np.array([r[key] for r in side]) for side in sides]
            return x[:,None],y[None,:]

        a,b = vector("mount")
        u,v = vector("speed")
        w,x = vector("pitch")
        y,z = vector("span")
        s,t = vector("fraction")
        dx,dy = abs(np.log(w/x)),abs(np.log((y/s)/(z/t)))
        motion = abs(u-v)
        allowed = (a==b) & (motion<=5.) & (dx<=np.log(1.25)) & (dy<=np.log(1.25))
        score = dx+dy+motion*.05
        left,right = np.where(allowed)
        used,seen = set(),set()
        for k in np.argsort(score[left,right],kind="stable"):
            i,j = left[k],right[k]
            if i in used or j in seen:
                continue
            used.add(i)
            seen.add(j)
            r,q = sides[0][i],sides[1][j]
            yield dict(feature=feature,mount=r["mount"],name=r["name"],pts=r["pts"],
                       twin=q["name"],twin_pts=q["pts"],speed_difference=motion[i,j],
                       horizontal_ratio=np.exp(dx[i,j]),vertical_ratio=np.exp(dy[i,j]),
                       target_slope=r["slope"],twin_slope=q["slope"],mm=r["full_mm"]-q["full_mm"])


def simultaneous(records,letters):
    """Compare locations within one native exposure. Use only complete pairs."""
    groups = {}
    for row in records+letters:
        if "mm" in row or "right_mm" in row:
            groups.setdefault((row["panel"],row["name"],row["pts"]),{})[row["feature"]] = row
    for (panel,name,pts),group in groups.items():
        for first,last in [("left","right"),("qr_left","qr_right"),("middle_join","right"),
                           ("right","far_case"),("right","white_join"),("all","one"),("ska","app")]:
            if first not in group or last not in group:
                continue
            a,b = group[first],group[last]
            row = dict(panel=panel,name=name,pts=pts,mount=a["mount"],first=first,last=last)
            if "slope" in a:
                row.update(first_slope=a["slope"],last_slope=b["slope"],
                           delta=b["slope"]-a["slope"],mm=b["full_mm"]-a["full_mm"])
            else:
                row.update(dx=b["dx"]-a["dx"],dy=b["dy"]-a["dy"],
                           mm=b["right_mm"]-a["right_mm"],fraction=b["v"]-a["v"])
            yield row


def run(args):
    """Run after verification of the fixed-geometry, fixed-clock upstream experiment."""
    root = args.spec.resolve().parent
    config = root/"ptz_panel_shape.json"
    plan = read(config)
    labels = [plan[k] for k in ("instance","twin","neighbour")]
    require(plan["schema"]=="rinkspace.ptz-panel-shape/1" and len(set(labels))==3
            and all(label.isalnum() for label in labels) and plan["min_span_px"]>=70
            and isinstance(plan["twin_stride"],int) and plan["twin_stride"]>0,
            "invalid panel test")
    previous.run(args)
    views,ref = local.view_pool(args)
    base_dir = (ref/"opening_joint"/"separation").resolve()
    parent = base_dir/"transverse"/"summary.json"
    out = (base_dir/"panel").resolve()
    require(out.parent==base_dir and out.name=="panel" and (out/"native").resolve().parent==out,
            "invalid panel folder")
    (out/"native").mkdir(exist_ok=True,parents=True)
    key = dict(previous=digest(parent),config=digest(config),review=digest(Path(im.__file__)),
               session=digest(Path(__file__)),modes=list(MODES),
               readers=local.source_key(im.frames,im.locate,im.edges.occlusions,im.edges.footprint))
    receipt = out/"summary.json"
    if receipt.exists():
        result = read(receipt)
        require(result["key"]==key and all(digest(out/k)==val for k,val in result["hashes"].items()),
                "changed panel evidence")
        print("verified panel",result["totals"],flush=True)
        return 0
    result = execute(views,plan,root,out,args.workers)
    reference = read(parent)["totals"]
    require(all(result["totals"][k]==reference[k] for k in ("shots","programmes","frames","middle")),
            "incomplete camera coverage")
    files = [out/(s+".csv") for s in ("coverage","edges","letters","pairs","matched","metrics",
                                        "clock","broadcast","clips")]
    files.extend(sorted((out/"native").glob("*.npz")))
    hashes = {p.relative_to(out).as_posix():digest(p) for p in files}
    save_json(receipt,dict(key=key,hashes=hashes,**result))
    print("panel",result["totals"],flush=True)
    return 0
