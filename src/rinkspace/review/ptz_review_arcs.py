"""Bidirectional image tracking of painted rings, with a separate target-edge test.

Only projected geometry and masked luma enter the reader. No previous alarm,
displacement, neighbouring solution or historical label is passed to the fit.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import ptz_ring_check as ring
from .ptz_acceptance import table
from .ptz_inputs import require
from .ptz_review_shapes import dot, peak

NX, NY = 132, 40
U = np.arange(-int(1.36*NX), int(1.36*NX)+1, dtype=np.float32)/NX
V = np.arange(-int(1.54*NY), int(1.54*NY)+1, dtype=np.float32)/NY
COL, ROW = np.meshgrid(U, V)
R2 = COL**2+ROW**2
IY, IX = np.indices(R2.shape)


@dataclass
class Frame:
    pts: int
    ellipse: np.ndarray
    contrast: np.ndarray
    mask: np.ndarray
    edge: dict


def erode(mask, w, h):
    return cv2.erode(mask.astype(np.uint8), np.ones((h,w),np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)>0


def normalize(image, projected):
    """The common coordinate system only compensates known pan, tilt and zoom."""
    cx,cy,a,b,tilt = projected
    x = (cx+COL*a).astype("f")
    y = (cy+ROW*b+COL*tilt).astype("f")
    raw = cv2.remap(image,x,y,cv2.INTER_LINEAR)
    blocked = cv2.remap((image==0).astype("f"),x,y,cv2.INTER_LINEAR,borderValue=1.)
    mask = erode((raw>103)&(raw<244)&(blocked==0),5,3)
    return cv2.GaussianBlur(raw.astype("f"),(5,3),.9,sigmaY=.7),mask


def stencils(base,mask,ellipses):
    """Horizontal and vertical two-point contrasts on staggered grids.

    Sample in the original pixel metric. Stencils touching the HUD, person,
    off-frame pixels, or invalid projection never vote for an edge.
    """
    cx,cy,a,b,s = ellipses[0]
    region = (R2<1.34**2)&(R2>(.62 if len(ellipses)==1 else .39)**2)
    sites = []
    for j,(du,dv) in enumerate(((0,4),(9,0))):
        allowed = erode(mask,2*du+1,2*dv+1)&region
        if du:
            allowed &= abs(COL)>.48
        y,x = np.where(allowed&(IX%2==j)&(IY%4==(IX//4+j*2)%4))
        sites.append(np.c_[x-du,y-dv,x+du,y+dv,x%4==j])
    xm,ym,xp,yp,fit = np.vstack(sites).T
    h = U[np.r_[xp,xm]].astype(float)
    v = V[np.r_[yp,ym]].astype(float)
    xy = cx+a*h, cy+s*h+b*v
    return xy,(base[yp,xp]-base[ym,xm]).astype(float),fit.astype(bool),.5*(U[xp]+U[xm])


def gradients(p,xy,ellipses,jac=False):
    # Reuse the projected paint and anisotropic blur equation, but measure
    # signed edge contrasts. Constant brightness and illumination vanish.
    model = np.r_[p[:8],0.,0.,0.,p[-2:]]
    values = ring.band_residual(model,xy,0.,ellipses,jac)
    first,last = np.split(values,2)
    diff = first-last
    return np.c_[diff[:,:8],diff[:,-2:]] if jac else diff


def cosine(a,b):
    return float((a@b)/max(1.e-8,np.linalg.norm(a)*np.linalg.norm(b)))


def edge_fit(base,mask,ellipses):
    """Read current-frame edges independently with diameter and centre both free."""
    _,_,a,b,_ = ellipses[0]
    if not (60<a<1500 and 6<b<450):
        return dict(status="scale")
    xy,target,train,h = stencils(base,mask,ellipses)
    if min(train.sum(),(~train).sum())<560:
        return dict(status="coverage")
    shape = tuple(grid[np.tile(train,2)] for grid in xy)
    start = np.array([0.,0.,0.,0.,0.,0.,min(.077*a,22.),2.35,16.,12.])
    high = np.array([.22*a,min(20.,.45*b),.18,.25,12.,.25,min(.31*a,75.),10.,60.,55.])
    low = np.r_[-high[:6],1.,.85,2.,0.]
    active = np.ones(len(start), bool)
    if len(ellipses)==1:
        active[[5,9]] = False
        start[~active] = 0.
    def expand(x):
        p = start.copy()
        p[active] = x
        return p
    result = least_squares(lambda p: gradients(expand(p),shape,ellipses)-target[train],start[active],
                           jac=lambda p: gradients(expand(p),shape,ellipses,True)[:,active],
                           bounds=(low[active],high[active]),
                           max_nfev=20,x_scale="jac",loss="soft_l1",f_scale=2.25,ftol=3.e-5)
    p = expand(result.x)
    # Check the displacement on interleaved visible samples, keeping all nuisance
    # derivatives in the normal equations. A second centre vote is not a diameter vote.
    other = tuple(grid[np.tile(~train,2)] for grid in xy)
    fit = gradients(p,other,ellipses)
    J = gradients(p,other,ellipses,True)
    obs = target[~train]
    diff = obs-fit
    w = (1+(diff/2.25)**2)**(-.25)
    delta = np.linalg.lstsq(J*w[:,None],diff*w,rcond=1.e-7)[0]
    score = cosine(fit,obs)
    row = dict(dx=p[0],width=2*a*p[2],check_dx=p[0]+delta[0],check_width=2*a*(p[2]+delta[2]),
               dy=p[1],height=2*b*p[3],tilt=p[4],opening=p[5],blur_x=p[6],blur_y=p[7],
               paint=p[8],hole=p[9],score=score,mad=float(np.median(abs(diff))),iterations=result.nfev)
    for name,side in (("left",-1),("right",1)):
        x = side*h[~train]
        use = (x>.24)&(abs(fit)>max(1.,.08*p[8]))
        row[name] = int(use.sum())
        row[name+"_ncc"] = cosine(fit[use],obs[use])
        row[name+"_tip"] = int((use&(x>.87)).sum())
        row[name+"_span"] = float(x[use].max(initial=0))
    if not result.success or (abs(p[:5])>=.96*high[:5]).any() or p[6]>.98*high[6]:
        status = "unstable"
    elif min(row["left"],row["right"])<24 or row["left_span"]+row["right_span"]<1.1:
        status = "one_side"
    elif p[8]<6 or score<.72 or min(row["left_ncc"],row["right_ncc"])<.68:
        status = "faint"
    elif abs(delta[0])>3.5 or 2*a*abs(delta[2])>8:
        status = "split"
    else:
        status = "direct"
    row["status"] = status
    row["clear"] = int(status=="direct" and score>=.78 and p[8]>=7 and
                       min(row["left_ncc"],row["right_ncc"])>=.73)
    return row


def prepare(t,image,ellipses,broad=False,edge=None):
    base,mask = normalize(image,ellipses[0])
    if edge is None:
        edge = edge_fit(base,mask,ellipses)
    # A local signed gradient descriptor. Truncate strong artwork and scratches.
    if broad:
        base = cv2.GaussianBlur(base,(11,7),2.1,sigmaY=1.25)
    y = cv2.Sobel(base,cv2.CV_32F,0,1,ksize=3)
    x = cv2.Sobel(base,cv2.CV_32F,1,0,ksize=3)
    valid = (erode(mask,13,9) if broad else erode(mask,5,5))&(R2>(.62 if len(ellipses)==1 else .29)**2)&(R2<1.33**2)
    contrast = np.stack([x*1.55,y],axis=2)
    contrast *= (valid/np.sqrt(22**2+(contrast**2).sum(2)))[:,:,None]
    return Frame(t,ellipses[0],contrast,valid.astype("f"),edge)


def load(folder):
    groups,broad = defaultdict(dict),defaultdict(dict)
    index = table(folder/"index.csv")
    with np.load(folder/"native.npz") as f:
        for r in index:
            t,m = int(r["pts"]),r["material"]
            if r["status"]!="native":
                groups[m][t] = None
                continue
            name = r["name"]
            ab = f["p"+name]
            if m.endswith(":inner"):
                ab = ab[:1]
            ab[:,:2] -= [int(r["x"]),int(r["y"])]
            photo = f["i"+name]
            groups[m][t] = prepare(t,photo,ab)
            if groups[m][t].edge["status"]=="direct":
                broad[m][t] = prepare(t,photo,ab,True,groups[m][t].edge)
    return groups,broad,index

def register(src,dst,side):
    """Masked signed-gradient correlation on a single visible lobe."""
    rx,ry = 16,9
    x0,x1 = ((-158,-22) if side<0 else (22,158))
    cx,cy = len(U)//2,len(V)//2
    fixed = np.s_[cy-48:cy+49,cx+x0:cx+x1]
    scan = np.s_[cy-48-ry:cy+49+ry,cx+x0-rx:cx+x1+rx]
    m,n = src.mask[fixed],dst.mask[scan]
    a,b = src.contrast[fixed],dst.contrast[scan]
    cover = dot(n,m)
    power = dot(n,(a*a).sum(2))*dot((b*b).sum(2),m)
    score = dot(b,a)/np.sqrt(np.maximum(power,1.))
    score[(cover<.14*m.size)|(power<(cover*.013)**2)] = -1.
    top = peak(score,rx,ry,5)
    if top is None:
        return
    x,y,ncc,gap = top
    return x/NX,y/NY,ncc,gap,float(cover[ry+round(y),rx+round(x)])/m.size


def link(src,dst):
    """Track both arcs in each direction. Do not read the target's fitted offset."""
    _,_,a,b,s = dst.ellipse
    _,_,u,v,w = src.ellipse
    offsets = []
    details = {}
    for name,side in (("left",-1),("right",1)):
        f = register(src,dst,side)
        r = register(dst,src,side)
        if not f or not r:
            return dict(details,stage=name+"_no_peak")
        dx,dy = np.add(f[:2],r[:2])
        cycle = np.hypot(a*dx,b*dy+s*dx)
        du,dv = .5*np.subtract(f[:2],r[:2])
        ncc,gap = min(f[2],r[2]),min(f[3],r[3])
        details.update({name+"_ncc":ncc,name+"_gap":gap,name+"_cycle":cycle,
                        name+"_overlap":min(f[4],r[4]),name+"_fwd":a*f[0],name+"_back":a*r[0],
                        name+"_du":du,name+"_dv":dv})
        if ncc<.68 or gap<.012 or cycle>2.:
            return dict(details,stage=name+"_ambiguous")
        x = (src.edge["dx"]+side*.5*src.edge["width"])/u
        y = (src.edge["dy"]-w*src.edge["dx"]/u)/v
        offsets.append([(x+du)*a,(y+dv)*b+s*(src.edge["dx"]/u+du)])
    left,right = offsets
    return dict(details,dx=.5*(left[0]+right[0]),width=right[0]-left[0],dy=.5*(left[1]+right[1]),
                stage="linked")


def neighbour(seq,t,step,radius,sign,attempts):
    anchors = [seq.get(t+i*step*sign) for i in range(1,radius+1)]
    def quality(ref):
        e = ref.edge
        return e["score"]+.25*min(e["left_ncc"],e["right_ncc"])-.018*(abs(t-ref.pts)//step)
    # Pick by image clarity and proximity before testing correspondence. Never
    # choose an anchor by agreement with a warning, sign, or target measurement.
    good = [a for a in anchors if a is not None and a.edge.get("clear")]
    for ref in sorted(good,key=quality,reverse=True):
        result = link(ref,seq[t])
        attempts.append(dict(source=ref.pts,direction=sign,**result))
        if result["stage"]=="linked":
            return dict(result,source=ref.pts)
    return None


def verify(seq,t,step,radius,attempts):
    """Both anchors must transfer. The decision is made on target edges only."""
    frame = seq[t]
    if frame is None:
        return dict(stage="unavailable")
    row = dict(frame.edge)
    if row["status"]!="direct":
        return dict(row,stage="no_edges")
    failed = []
    for name,sign in (("prior",-1),("next",1)):
        hit = neighbour(seq,t,step,radius,sign,attempts)
        if hit is None:
            failed.append(name)
            continue
        for h in ("source","dx","width","dy"):
            row[name+"_"+h] = hit[h]
    if failed:
        return dict(row,stage="_".join(failed)+"_missing")
    if max(abs(row[q+"_dy"]-row["dy"]) for q in ("prior","next"))>2.:
        return dict(row,stage="vertical_conflict")
    for prop,tol in (("dx",5.),("width",10.)):
        values = [row[k+prop] for k in ("","check_","prior_","next_")]
        row[prop+"_spread"] = max(values)-min(values)
        row[prop+"_consistent"] = int(row[prop+"_spread"]<=tol)
    return dict(row,stage="verified" if row["dx_consistent"] else "horizontal_conflict")


def run(folder,step,radius):
    cv2.setNumThreads(1)
    groups,broad,index = load(folder)
    checks,attempts,edges = [],[],[]
    for r in index:
        t,m = int(r["pts"]),r["material"]
        seq = groups[m]
        frame = seq[t]
        edges.append(dict(pts=t,material=m,target=r["target"],**(
            frame.edge if frame is not None else dict(status=r["status"]))))
        if int(r["target"]):
            links = []
            result = verify(seq,t,step,radius,links)
            fine = result["stage"]
            attempts.extend(dict(pts=t,material=m,scale="fine",**a) for a in links)
            scale = "fine"
            # Retry incomplete registration only. Never retry a sub-threshold
            # edge, change its value, or replace conflicting two-sided tracks.
            if fine.endswith("_missing"):
                extra = []
                alt = verify(broad[m],t,step,radius,extra)
                attempts.extend(dict(pts=t,material=m,scale="broad",**a) for a in extra)
                if not alt["stage"].endswith("_missing"):
                    # An available fine-scale transfer must also agree.
                    for side in ("prior_","next_"):
                        for prop,tol in (("dx",5.),("dy",2.),("width",10.)):
                            field = side+prop
                            if field in result and abs(result[field]-alt[field])>tol:
                                alt["stage"] = "scale_conflict"
                    result,scale = alt,"broad"
            checks.append(dict(pts=t,material=m,scale=scale,fine_stage=fine,**result))
    require(len(checks)==sum(int(r["target"]) for r in index),"missing target evaluation")
    return checks,attempts,edges
