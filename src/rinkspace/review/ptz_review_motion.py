"""Independent native texture patches for motion, slow drift and paired reversal checks."""

import cv2
import numpy as np

from ..session.ptz_resection import flow_error, shot_flow
from .ptz_signals import sector_pulses
from .ptz_replay import slow_drift
from .ptz_review_shapes import peak


def features(y, hide, excluded):
    # Distinct from the original half-resolution sparse LK navigation tracks.
    score = cv2.cornerMinEigenVal(y,blockSize=13,ksize=3)
    score[:26] = score[-26:] = 0
    score[:,:26] = score[:,-26:] = 0
    for x0,y0,x1,y1 in hide:
        score[max(0,int(y0)-27):int(y1)+28,max(0,int(x0)-27):int(x1)+28]=0
    for x,y0 in excluded:
        cv2.circle(score,(int(round(x)),int(round(y0))),14,0,-1)
    # Limit repeated support from a single text region.
    scores = score.reshape(15,72,24,80).transpose(0,2,1,3).reshape(360,-1)
    cols = scores.argmax(1)
    levels = scores[np.arange(len(cols)),cols]
    ids = np.argsort(-levels)[:150]
    ids = ids[levels[ids]>.00012]
    return np.c_[ids%24*80+cols[ids]%80,ids//24*72+cols[ids]//80]


def locate(a,b,x,y):
    r=20
    patch=a[y-r:y+r+1,x-r:x+r+1]
    if patch.shape!=(41,41) or patch.std()<8:
        return None
    l=max(x-r-205,0)
    t=max(y-r-104,0)
    part=b[t:y+r+105,l:x+r+206]
    scores=cv2.matchTemplate(part,patch,cv2.TM_CCOEFF_NORMED)
    _,top,_,(u,v)=cv2.minMaxLoc(scores)
    if top<.87 or min(u,v)<1 or u>=scores.shape[1]-1 or v>=scores.shape[0]-1:
        return None
    shift=peak(scores[v-1:v+2,u-1:u+2],1,1,1)
    if not shift:
        return None
    scores[max(0,v-6):v+7,max(0,u-6):u+7]=-1
    if top-scores.max()<.075:
        return None
    return np.array([l+u+r+shift[0],t+v+r+shift[1]])


def match(a,b,hide,next_hide,excluded):
    for x,y in features(a,hide,excluded):
        q=locate(a,b,x,y)
        if q is None:
            continue
        s,t=np.rint(q).astype(int)
        if any(x0-27<=s<=x1+27 and y0-27<=t<=y1+27 for x0,y0,x1,y1 in next_hide):
            continue
        back=locate(b,a,s,t)
        if back is not None and np.linalg.norm(back-[x,y]+q-[s,t])<.55:
            yield [x,y,*q]


def native_pair(a,b,hide,next_hide,excluded):
    """Full-resolution disjoint sites, cycle consistency and normalized patch checks."""
    score=cv2.cornerMinEigenVal(a,blockSize=9,ksize=3)
    score[:21]=score[-21:]=0
    score[:,:21]=score[:,-21:]=0
    for x0,y0,x1,y1 in hide:
        score[max(0,int(y0)-22):int(y1)+23,max(0,int(x0)-22):int(x1)+23]=0
    for x,y in excluded:
        cv2.circle(score,(int(round(x)),int(round(y))),11,0,-1)
    cells=score.reshape(30,36,48,40).transpose(0,2,1,3).reshape(1440,-1)
    cells=np.ascontiguousarray(cells)
    pick=cells.argmax(1)
    ids=np.flatnonzero(cells[np.arange(len(pick)),pick]>.000025)
    if not len(ids):
        return []
    p=np.c_[ids%48*40+pick[ids]%40,ids//48*36+pick[ids]//40].astype("f")
    opts=dict(winSize=(31,31),maxLevel=4,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    r,rev,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    mask=(ok[:,0]>0)&(rev[:,0]>0)&(np.linalg.norm(p-r,axis=1)<.45)
    mask &= ((q>20)&(q<[1899,1059])).all(1)
    for x0,y0,x1,y1 in next_hide:
        mask &= ~((q[:,0]>x0-22)&(q[:,0]<x1+22)&(q[:,1]>y0-22)&(q[:,1]<y1+22))
    p,q=p[mask],q[mask]
    if not len(p):
        return []
    grid=np.indices((25,25))[::-1].transpose(1,2,0).reshape(1,-1,2)-12.
    def patches(image,loc):
        x=cv2.remap(image,(loc[:,None,:]+grid).astype('f'),None,cv2.INTER_LINEAR).astype('f')
        return x-x.mean(1,keepdims=True)
    x,y=patches(a,p),patches(b,q)
    norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
    keep=((x*y).sum(1)>.90*norm)&(norm>625*6.**2)
    return np.c_[p[keep],q[keep]]


def measure(w,f,c,k,frames,requests):
    idx,old,cadence=shot_flow(w,k,c)
    bag=[]
    extra=[]
    for j,a,hide,b,next_hide in frames:
        points=old[idx==j,:2]
        bag.extend([j,*pair] for pair in match(a,b,hide,next_hide,points))
        extra.extend([j,*pair] for pair in native_pair(a,b,hide,next_hide,points))
    details,out=reduce_pairs(f,c,bag,cadence,requests)
    dense,second=reduce_pairs(f,c,extra,cadence,requests)
    for key,values in second.items():
        out.setdefault(key,{}).update({"dense_"+h:x for h,x in values.items()})
    for r in dense:
        r["method"]="native"
    for r in details:
        r["method"]="ncc"
    return details+dense,out


def reduce_pairs(f,c,bag,cadence,requests):
    if not bag:
        return [],{}
    raw=np.asarray(bag)
    ids=raw[:,0].astype(int)
    pairs=raw[:,1:]
    diff,_,ok=flow_error(f,c,ids,pairs)
    ok &= np.isfinite(diff).all(1)
    # Alternate spatial neighbours within a sector instead of ranking by residual.
    group=np.full(len(ids),-1)
    sector=(pairs[:,0]//640).astype(int)
    for code in np.unique(3*ids+sector):
        rows=np.flatnonzero(ok&(3*ids+sector==code))
        order=np.lexsort((pairs[rows,0],pairs[rows,1]))
        group[rows[order]]=np.arange(len(rows))%2
    details=[dict(pts=int(c.pts[i]),x=x,y=y,u=u,v=v,dx=e[0],dy=e[1],group=int(h))
             for i,(x,y,u,v),e,h in zip(ids,pairs,diff,group)]
    out={key:{} for key in requests}
    for j in (0,1):
        keep=group==j
        if not keep.any():
            continue
        ticks,p,e=ids[keep],pairs[keep],diff[keep]
        pulses=sector_pulses(ticks,p,e,len(c.pts))
        slow=slow_drift(ticks,p,e,cadence,c.time[1]-c.time[0])
        for key,item in out.items():
            i,name,material=key
            if name=="flow":
                at=ticks==i
                item[f"n{j}"]=int(at.sum())
                if at.sum()>=8 and np.ptp(p[at,0])>=600:
                    item[f"x{j}"]=float(np.median(np.linalg.norm(e[at],axis=1)))
            elif name=="reversal":
                part,axis=material.split(".")
                code=2*("left","middle","right").index(part)+"xy".index(axis)
                val=pulses["reversal_delta"][i,code]
                if np.isfinite(val):
                    item[f"delta{j}"]=float(val)
                    if pulses["reversal_alarm"][i,code]:
                        item[f"x{j}"]=float(val)
                    elif i>=2 and i+1<len(c.pts) and np.isfinite(pulses["reversal_delta"][i-1:i+2,code]).all():
                        item[f"x{j}"]=0.
            else:
                for side,vector in enumerate(slow["slow_drift"][i]):
                    if np.isfinite(vector).all():
                        item[f"s{side}_{j}"]=float(np.linalg.norm(vector))
    return details,out
