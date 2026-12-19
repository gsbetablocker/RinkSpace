"""Blind native readers for previously unresolved whole visits. No solver or camera writes."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from . import ptz_review_audit as audit, ptz_review_reread as rd, ptz_review_queue as queue
from . import ptz_review_counterproof as proof, ptz_review_tracking as tracking
from . import ptz_review_motion as motion, ptz_review_shapes as shapes
from .ptz_audit import save_json
from .ptz_inputs import digest, frames, read, require
from .ptz_report import csv_file


def dense_tracks(a, b, hide, following, old):
    """Track full resolution tiles in both directions, excluding original sites and both masks."""
    score = cv2.cornerMinEigenVal(a,blockSize=7,ksize=3)
    score[:18] = score[-18:] = 0
    score[:,:18] = score[:,-18:] = 0
    for x,y,u,v in hide:
        score[max(0,int(y)-20):int(v)+21,max(0,int(x)-20):int(u)+21] = 0
    for x,y in old:
        cv2.circle(score,(round(x),round(y)),10,0,-1)
    cells = score.reshape(60,18,96,20).transpose(0,2,1,3).reshape(-1,360)
    pick = cells.argmax(1)
    ids = np.flatnonzero(cells[np.arange(len(pick)),pick]>.000025)
    if not len(ids):
        return []
    p = np.c_[ids%96*20+pick[ids]%20,ids//96*18+pick[ids]//20].astype("f")
    opt = dict(winSize=(25,25),maxLevel=5,
               criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,40,.005))
    q,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,p,None,**opt)
    r,rev,_ = cv2.calcOpticalFlowPyrLK(b,a,q,None,**opt)
    good = (ok[:,0]>0)&(rev[:,0]>0)&(np.linalg.norm(p-r,axis=1)<.35)
    good &= ((q>18)&(q<[1901,1061])).all(1)
    for x,y,u,v in following:
        good &= ~((q[:,0]>x-20)&(q[:,0]<u+20)&(q[:,1]>y-20)&(q[:,1]<v+20))
    p,q = p[good],q[good]
    if not len(p):
        return []
    grid = np.indices((19,19))[::-1].transpose(1,2,0).reshape(1,-1,2)-9.
    def patches(im,t):
        values = cv2.remap(im,(t[:,None,:]+grid).astype("f"),None,cv2.INTER_LINEAR).astype("f")
        return values-values.mean(1,keepdims=True)
    x,y = patches(a,p),patches(b,q)
    norm = np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    keep = ((x*y).sum(1)>.93*norm)&(norm>361*6.**2)
    return np.c_[p[keep],q[keep]]


def paint(loops,image,hide,light):
    """Fit the polarity and blur of a known print on two disjoint sets of original pixels.

    Standardize locally so that exposure and contrast are nuisance variables. Reject
    ambiguous blur/position pairs and invalidate occluded readings on either grid.
    """
    if not loops or not all(np.isfinite(p).all() for p in loops):
        return {}
    pts = np.vstack(loops)
    low = np.floor(pts.min(0)).astype(int)
    high = np.ceil(pts.max(0)).astype(int)
    size = high-low+1
    if min(size)<8 or size.prod()>260000 or np.any(low<9) or np.any(high>[1910,1070]):
        return {}
    rx,ry = np.minimum([27,18],np.minimum(low-5,[1914,1074]-high))
    if min(rx,ry)<4:
        return {}
    low -= 5
    w,h = size+10
    x,y = low
    pad = 24
    raw = np.zeros((3*h,3*(w+pad*2)),np.uint8)
    cv2.fillPoly(raw,[np.rint(((p-low+[pad,0])*3+1)*8).astype(np.int32) for p in loops],255,shift=3)
    pattern = cv2.resize(raw,(w+2*pad,h),interpolation=cv2.INTER_AREA).astype("f")/255
    if not light:
        pattern = -pattern
    src = image[y-ry:y+h+ry,x-rx:x+w+rx].astype("f")
    # A broad local background cancels shading while preserving letters and their holes.
    def contrast(z):
        return cv2.GaussianBlur(z,(5,5),.85)-cv2.blur(z,(23,17))
    obs = contrast(src)
    yy,xx = np.indices((h,w))
    yy += y
    xx += x
    valid = np.ones(xx.shape,bool)
    for l,t,r,b in hide:
        valid &= ~((xx>=l-rx-4)&(xx<=r+rx+4)&(yy>=t-ry-4)&(yy<=b+ry+4))
    out = {}
    for j in range(2):
        use = valid&(((xx//6+yy//7)%2)==j)
        if use.sum()<85 or min(np.ptp(xx[use]),np.ptp(yy[use]))<8:
            continue
        energy = shapes.dot(obs**2,use.astype("f"))
        candidates = []
        for blur in range(1,44,4):
            target = contrast(cv2.blur(pattern,(blur,1)))[:,pad:pad+w]*use
            power = float((target**2).sum())
            if power<.001*use.sum():
                continue
            corr = shapes.dot(obs,target)/np.sqrt(np.maximum(energy,16*use.sum())*power)
            hit = shapes.peak(corr,rx,ry,max(6,blur//4))
            if hit:
                candidates.append((*hit,blur))
        if not candidates:
            continue
        a,b,score,gap,length = max(candidates,key=lambda r:r[2])
        out.update({f"score{j}":score,f"gap{j}":gap,f"blur{j}":length})
        if score<.72 or score>1.001 or gap<.085:
            continue
        if any(sc>=score-.035 and np.hypot(u-a,v-b)>1.5 for u,v,sc,_,_ in candidates):
            continue
        out.update({f"x{j}":a,f"y{j}":b})
    return out


def annulus(pic,ellipse):
    """Recover centre and diameter independently on interleaved blocks of opposite edges."""
    cx,cy,a,b,s = ellipse
    if min(pic.shape)<12 or not 60<a<1500 or not 6<b<450:
        return {}
    h,low,high = proof.column_pairs(pic,ellipse)
    z = ((high-low)*.5)**2
    out = dict(columns=len(h))
    groups = np.floor(10*h).astype(int)%2
    for j in range(2):
        q = h[groups==j]
        if len(q)<24 or min((q<-.45).sum(),(q>.45).sum(),(abs(q)<.3).sum())<5 or min(-q.min(),q.max())<.65:
            continue
        coef,_,rank,_ = np.linalg.lstsq(np.c_[q*0+1,q,q*q],z[groups==j],rcond=None)
        if rank<3 or coef[2]>=0:
            continue
        center = -.5*coef[1]/coef[2]
        height = np.sqrt(max(0.,coef[0]-coef[2]*center**2))
        pred = coef[0]+coef[1]*h+coef[2]*h*h
        if pred.min()<=0 or not .7*b<=height<=1.3*b:
            continue
        error = float(np.sqrt(np.mean((np.sqrt(pred)-np.sqrt(z))**2)))
        out[f"rms{j}"] = error
        if error<=.8:
            out[f"x{j}"] = a*center
            out[f"width{j}"] = 2*a*(height/np.sqrt(-coef[2])-1)
    return out


def ice(f,c,i,pix,keys,y,hide,labels,raw):
    """Refine a fresh, evenly spaced comb of vertical scans at native resolution."""
    columns,out = {},{}
    if "frame" not in pix:
        return out
    for pid,name in enumerate(pix["labels"]):
        if name not in labels:
            continue
        ids = np.flatnonzero((pix["frame"]==i)&(pix["pid"]==pid))
        if not len(ids):
            continue
        ring = pid>=int(pix["stripes"])
        x = (shapes.gr.X[pix["col"][ids],None]+[-23,-8,7,22]).ravel()
        seed = np.repeat(pix["station"][ids],4,axis=0).ravel()
        _,yy,g,good = shapes.gr.at_x(f,c,keys[name],np.full(len(seed),i),np.repeat(x,2),seed,5)
        rows,slopes = yy.reshape(-1,2),g.reshape(-1,2)
        use = (good&(abs(g)<.18)&(yy>235)&(yy<1051)).reshape(-1,2).all(1)
        if ring:
            use &= (rows[:,1]-rows[:,0]>21)&(rows[:,1]-rows[:,0]<140)
        use &= ~shapes.footprint(np.c_[x,rows.mean(1)],np.c_[x*0+7,np.ptp(rows,axis=1)/2+27],hide)
        if not use.any():
            continue
        x,rows,slopes = x[use],rows[use],slopes[use]
        u = np.arange(-6,7)
        off = np.arange(-24,25)
        yy = rows[:,:,None,None]+slopes[:,:,None,None]*u+off[None,None,:,None]
        uv = np.stack((np.broadcast_to(x[:,None,None,None]+u,yy.shape),yy),axis=-1)
        vals = cv2.remap(y,uv.astype("f").reshape(-1,len(u),2),None,cv2.INTER_LINEAR)
        bands = np.median(vals.reshape(len(x)*2,len(off),len(u)),axis=2).astype("f")
        strength = np.gradient(cv2.GaussianBlur(bands,(9,1),1.25),axis=1).reshape(len(x),2,-1)
        strength[:,0] *= -1
        local = (strength>=.55)&(strength>=np.roll(strength,1,2))&(strength>np.roll(strength,-1,2))
        local[:,:,:2] = local[:,:,-2:] = False
        peaks = np.where(local,strength,0.)
        width = off[None,:]-off[:,None]
        valid = abs(width)<=5 if ring else (width>=4)&(width<=18)
        scores = np.minimum(peaks[:,0,:,None],peaks[:,1,None,:])*valid
        lo,hi = np.unravel_index(scores.reshape(len(x),-1).argmax(1),valid.shape)
        top = scores[np.arange(len(x)),lo,hi]
        close = (abs(off[None,:,None]-off[lo,None,None])<4)&(abs(off[None,None,:]-off[hi,None,None])<4)
        ok = (top>=.55)&(np.where(close,0.,scores).max((1,2))<.85*top)
        if not ok.any():
            continue
        X = x[ok]
        pos = np.c_[lo[ok],hi[ok]]
        idx = np.where(ok)[0][:,None],np.arange(2)[None,:]
        a,b,d = [strength[(*idx,pos+j)] for j in (-1,0,1)]
        delta = off[pos]+np.clip(.5*(d-a)/np.maximum(1.e-7,2*b-d-a),-.5,.5)
        parts = (("far",delta[:,0]),("near",delta[:,1])) if ring else (("centre",delta.mean(1)),)
        for side,values in parts:
            label = name+"/"+side
            out[label] = shapes.split_readings(values,X)
            raw.extend(dict(pts=int(c.pts[i]),material=label,col=x0,value=v) for x0,v in zip(X,values))
            if not ring:
                columns[name] = dict(zip(X,values))
    for l,a in columns.items():
        for r,b in columns.items():
            if l==r:
                continue
            xs = sorted(a.keys() & b.keys())
            out[l+"/"+r] = shapes.split_readings(np.array([a[x]-b[x] for x in xs]),np.array(xs))
    return out


def observation(ctx,i,items,planes,hide,raw):
    f,c,w = ctx["field"],ctx["camera"],ctx["job"]
    y = planes[0]
    labels = {s for h,m in items if h in ("stripe_spacing","ice_offset","ice_vs_blue") for s in m.split("/")}
    lines = ice(f,c,i,ctx["pix"],ctx["keys"],y,hide,labels,raw) if labels else {}
    if any(h in ("ice_vs_blue","rail_offset") or m.startswith("top_") for h,m in items):
        board = shapes.board(f,c,w["metres"],i,planes,hide,ctx["grid"],ctx["end"])
    anchors = {}
    if ("short_side","motif_slope") in items:
        _,anchors = rd.motif(f,c,i,ctx["motif"],y,hide)
    ads = {}
    if any(h=="short_side" and (m.startswith("Ad") or m=="motif_slope") for h,m in items):
        for name,(xyz,split,_,_) in ctx["motif"].items():
            p = c.project(f.core,np.full(len(xyz),i),xyz)
            if not p["status"].any():
                ads[name] = paint(np.split(p["uv"][:-1],split),y,hide,False)
    for h,m in sorted(items):
        info = {}
        if h.startswith("ring_"):
            cones = tracking.projected(f,c,ctx["keys"],m,i)
            if cones is not None:
                pic = y.copy()
                for x0,y0,x1,y1 in hide:
                    pic[max(0,int(y0)-4):int(y1)+5,max(0,int(x0)-4):int(x1)+5] = 0
                info = annulus(pic,cones[0])
        elif h=="print":
            if m in ctx["letters"]:
                shape,_,light = ctx["letters"][m][:3]
                info = paint(rd.verify.visible_shapes(f,c,i,shape),y,hide,light)
        elif h=="short_side":
            if m=="near_ice_dy":
                info = shapes.close_ice(w,f,c,i,ctx["pose"],ctx["inv"],planes,hide)
            elif m.startswith("top_"):
                info = board.get(m,{})
            elif m=="motif_slope":
                if len(anchors)>=2:
                    left,right = anchors[0][1],anchors[-1][1]
                    info = dict(pair=left+"/"+right)
                    for j in ("0","1"):
                        if all("y"+j in ads.get(name,{}) for name in (left,right)):
                            info["x"+j] = ads[right]["y"+j]-ads[left]["y"+j]
            else:
                name,axis = m.rsplit("_",1)
                result = ads.get(name,{})
                info = {"x"+j:result[axis[-1]+j] for j in ("0","1") if axis[-1]+j in result}
        elif h=="rail_offset":
            info = board.get(m,{})
        elif h=="ice_vs_blue":
            info = rd.subtract(lines.get(m,{}),board.get("top",{}))
            info.update({"ice_"+a:b for a,b in lines.get(m,{}).items()})
            info.update({"top_"+a:b for a,b in board.get("top",{}).items()})
        else:
            info = lines.get(m,{})
        yield (i,h,m),info

def interval(r,c,w):
    h = r["reason"]
    if h in queue.MOTION:
        return [int(r["peak_pts"])]
    part = queue.span(r,w["step"])
    _,minimum = rd.limits(w,r)
    if len(part)>=minimum or h not in ("ring_contour","rail_offset"):
        return part
    # A short alternate trigger needs its own native shoulders, inside the same cut.
    pad = (minimum-1)*w["step"]
    return range(max(int(c.pts[0]),part[0]-pad),min(int(c.pts[-1]),part[-1]+pad)+1,w["step"])


def repeat(w,k,c,f,pix,rows):
    request,origin,links = rd.plan(w,c,pix,rows)
    boxes,clock = rd.people(w,c.pts)
    require(np.array_equal(clock,c.pts) and np.all(np.diff(clock)==w["step"]),"wrong mask or clock")
    hud = list((rd.policy(w) or w)["hud"])
    ctx = dict(job=w,field=f,camera=c,pix=pix,letters=rd.verify.named_templates(f,w,rows),
               keys={p["label"]:key for key,p in f.paths.items() if p["layer"]=="ice"},
               end=(rd.side.policy(w,k) or {}).get("end_sign"))
    for r in rows:
        if r["reason"] in ("rail_offset","ring_contour"):
            for t in interval(r,c,w):
                request[int(np.searchsorted(clock,t))].add((r["reason"],r["material"]))
    if any(r["reason"] in ("rail_offset","ice_vs_blue") or r["material"].startswith("top_") for r in rows):
        ctx["grid"] = rd.paired_grid(f,c,w["metres"],spacing=.024,cell=17)
    if any(r["material"]=="near_ice_dy" for r in rows):
        ctx.update(inv=rd.verify.resample(f,w,.23)[0],pose=c.pose(f.core,c.time))
    if any(r["reason"]=="short_side" for r in rows):
        ctx["motif"] = {m:rd.side.motif(f,m) for m in w["short_side"]["motifs"]}
    motion_ids = {i for values in links.values() for i in values}
    if links:
        idx,old,cadence = motion.shot_flow(w,k,c)
    needed = sorted(set(request)|motion_ids|{i+1 for i in motion_ids})
    native,bag,raw = {},[],[]
    for run in np.split(needed,np.flatnonzero(np.diff(needed)>48)+1):
        last = None
        for j,planes,gate in frames(w,clock[run[0]:run[-1]+1]):
            i = int(run[0]+j)
            hide = hud+boxes[i]+([gate["xy_bounds"]] if gate else [])
            if i in request and boxes[i]:
                native.update(observation(ctx,i,request[i],planes,hide,raw))
            if last is not None and boxes[i]:
                p0,h0 = last
                bag.extend([i-1,*point] for point in dense_tracks(p0,planes[0],h0,hide,old[idx==i-1,:2]))
            last = (planes[0].copy(),hide) if i in motion_ids and boxes[i] else None
    tracks = []
    if links:
        tracks,moves = motion.reduce_pairs(f,c,bag,cadence,links)
        native.update(moves)
    results = []
    for seq,r in enumerate(rows):
        h,m = r["reason"],r["material"]
        limit,minimum = rd.limits(w,r)
        for t in interval(r,c,w):
            i = int(np.searchsorted(clock,t))
            require(clock[i]==t,"off-clock reading")
            row = dict(seq=seq,pts=int(t),reason=h,material=m,limit=limit,minimum=minimum)
            if h=="print":
                name,axis = m.rsplit("/",1)
                first = origin[seq,i]
                a = [native.get((j,h,name),{}) for j in range(first,i+1)]
                row.update(start=int(clock[first]))
                for j in ("0","1"):
                    key = axis[-1]+j
                    if all(key in sample for sample in a):
                        if not axis.startswith("change_"):
                            row["x"+j] = a[-1][key]
                        elif first<i:
                            row["x"+j] = a[-1][key]-a[0][key]
            else:
                row.update(native.get((i,h,m),{}))
            results.append(row)
    details = [dict(pts=int(clock[i]),reason=h,material=m,**obs) for (i,h,m),obs in sorted(native.items())]
    return dict(readings=results,native=details,columns=raw,tracks=tracks)


def task(w,k,rows,dest,meta):
    cv2.setNumThreads(1)
    if not (dest/"done.json").is_file():
        f = audit.field(w)
        f.core.motion_projection_threads = 1
        path = w["out"]/"automatic"
        item = read(path/(k+".json"))
        file = path/item["selected"]/(k+".npz")
        pix = file.with_suffix(".pixels.npz")
        require(digest(file)==item["final"]["camera"] and digest(pix)==item["final"]["ledger"],"changed input")
        c = audit.replace_camera(file)
        with np.load(pix) as z:
            q = {h:z[h] for h in ("labels","frame","pid","station","col","stripes","words") if h in z}
        data = repeat(w,k,c,f,q,rows)
        dest.mkdir(parents=True,exist_ok=True)
        files = {}
        for name,values in dict(alarms=rows,**data).items():
            path = dest/(name+".csv")
            csv_file(path,values)
            files[path.name] = digest(path)
        save_json(dest/"done.json",dict(meta=meta,files=files))
    rd.verified(dest,meta)
    return len(rows)
