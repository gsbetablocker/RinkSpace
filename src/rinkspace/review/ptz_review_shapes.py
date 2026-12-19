"""New image measurements for active, uncorroborated PTZ warnings.

The readers know only projected geometry, masks, native planes and material IDs.
Neither the previous displacement nor its sign is a search prior.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import ptz_grazing as gr, ptz_observations as obs, ptz_rail_profiles as rail
from . import ptz_ring_check as ring, ptz_short_side as side
from .ptz_profiles import footprint


def peak(q, rx, ry, rival):
    y,x = np.unravel_index(q.argmax(), q.shape)
    if not (0 < x < 2*rx and 0 < y < 2*ry):
        return None
    value = q[y,x]
    alternate = q.copy()
    alternate[max(0,y-rival):y+rival+1,max(0,x-rival):x+rival+1] = -1.
    def sub(a,b,c):
        return float(np.clip(.5*(c-a)/max(1.e-8, 2*b-a-c),-.5,.5))
    return (x-rx+sub(*q[y,x-1:x+2]), y-ry+sub(*q[y-1:y+2,x]),
            float(value),float(value-alternate.max()))


def dot(image, template):
    return cv2.matchTemplate(np.asarray(image,np.float32),np.asarray(template,np.float32),cv2.TM_CCORR)


def artwork(loops, y, boxes):
    """Two disjoint sets of signed contour normals. No intensity template search."""
    loops = [p for p in loops if np.isfinite(p).all() and abs(p).max()<1.e5]
    out = {}
    if not loops:
        return out
    pts = np.vstack(loops)
    radius = 26
    lo = np.maximum(np.floor(pts.min(0)-5).astype(int), radius+3)
    hi = np.minimum(np.ceil(pts.max(0)+6).astype(int), [1917-radius,1077-radius])
    w,h = hi-lo
    if min(w,h)<9 or w*h>1600000:
        return out
    # Align high-resolution pixel centres, avoiding a one-sided raster bias.
    raw = np.zeros((h*3,w*3),np.uint8)
    cv2.fillPoly(raw,[np.rint(((p-lo)*3+1)*8).astype(np.int32) for p in loops],255,shift=3)
    model = cv2.resize(raw,(w,h),interpolation=cv2.INTER_AREA)
    x0,y0 = lo
    target = y[y0-radius:y0+h+radius,x0-radius:x0+w+radius]
    def gradient(image):
        smooth = cv2.GaussianBlur(image.astype('f'),(9,9),1.5)
        return [cv2.Sobel(smooth,cv2.CV_32F,*d) for d in ((1,0),(0,1))]
    dx,dy = gradient(model)
    gx,gy = gradient(target)
    # Rich stroke evidence outranks brightness level. Require both axes of texture.
    norm = np.sqrt(35.**2+gx*gx+gy*gy)
    gx,gy = gx/norm,gy/norm
    ok = (dx*dx+dy*dy)>120.**2
    ok[:3]=ok[-3:]=False
    ok[:,:3]=ok[:,-3:]=False
    for a,b,c,d in boxes:
        l,t = np.maximum([0,0],np.floor([a,b]).astype(int)-lo-radius-3)
        r,s = np.minimum([w,h],np.ceil([c,d]).astype(int)-lo+radius+4)
        if r>l and s>t:
            ok[t:s,l:r] = False
    yy,xx = np.indices(ok.shape)
    split = ((yy//8+xx//8)%2)
    for half in (0,1):
        m = ok & (split==half)
        if m.sum()<45 or np.ptp(xx[m])<9 or np.ptp(yy[m])<7:
            continue
        u,v = dx*m,dy*m
        bounds = np.hypot(u,v)
        if min(np.sum(abs(u)),np.sum(abs(v)))<bounds.sum()*.11:
            continue
        q = (dot(gx,u)+dot(gy,v))/bounds.sum()
        hit = peak(abs(q),radius,radius,5)
        if hit:
            x,z,score,gap = hit
            out.update({f"score{half}":score, f"gap{half}":gap,f"edges{half}":int(m.sum())})
            if score>=.52 and gap>=.085:
                out.update({f"x{half}":x,f"y{half}":z,f"polarity{half}":int(np.sign(q[round(z)+radius,round(x)+radius]))})
    if out.get("polarity0")!=out.get("polarity1"):
        out["polarity_conflict"]=1
    return out


def symmetry(image, boxes, conic):
    """Blind central symmetry on opposite arcs, with masked normalized correlation.

    Rotate a section of the left arc by 180 degrees and seek its opposite.
    The translation equals twice the centre shift. Independently test the other
    diagonal. The score has no dependence on the stored fitted contour.
    """
    cx,cy,a,b,tilt = conic
    rx = int(min(130,max(28,.4*a)))
    ry = int(min(22,max(10,.45*b)))
    # Exclude the central ice artwork. Masked samples contribute to neither norm.
    w = int(1.23*a)
    h = int(1.23*b+3)
    left = max(int(.24*a),rx+2)
    if left>=w-18 or b<6 or a<65 or a>1450:
        return {}
    def take(x,y):
        xx,yy = np.meshgrid(x,y)
        p = np.stack([xx+cx,cy+yy+xx*tilt/a],axis=2).astype("f")
        raw = cv2.remap(image,p,None,cv2.INTER_LINEAR)
        valid = (raw>102)&(raw<244)
        for x0,y0,x1,y1 in boxes:
            valid &= ~((p[:,:,0]>=x0-3)&(p[:,:,0]<=x1+3)&(p[:,:,1]>=y0-3)&(p[:,:,1]<=y1+3))
        # Smooth within the native resolution, suppress isolated scratches.
        valid = cv2.erode(valid.astype('uint8'),np.ones((3,3),np.uint8))
        if not valid.any():
            return valid.astype('f'),np.zeros_like(valid,dtype='f')
        raw = cv2.GaussianBlur(raw.astype('f'),(5,5),1.)
        raw -= np.median(raw[valid>0])
        return valid.astype('f'),np.clip(raw,-32,32)*valid
    base = np.arange(left,w+1)
    ans = {}
    for j,sy in enumerate((np.arange(-h,1), np.arange(1,h+1))):
        m,l = take(-base,-sy)
        n,r = take(np.arange(left-rx,w+1+rx),np.arange(sy[0]-ry,sy[-1]+ry+1))
        if m.mean()<.48 or n.mean()<.35:
            continue
        count = np.maximum(dot(n,m),1.)
        s,t = dot(n,l),dot(r,m)
        l2 = dot(n,l*l)-s*s/count
        r2 = dot(r*r,m)-t*t/count
        q = (dot(r,l)-s*t/count)/np.sqrt(np.maximum(l2*r2,1.))
        q[(count<.42*m.size)|(np.minimum(l2,r2)<count*3.0)] = -1.
        hit = peak(q,rx,ry,8)
        if hit:
            x,y,score,gap = hit
            ans.update({f"score{j}":score,f"gap{j}":gap,f"pixels{j}":int(count[round(y)+ry,round(x)+rx])})
            if .72<=score<=1.001 and gap>=.006:
                ans.update({f"x{j}":x/2,f"y{j}":(y+x*tilt/a)/2})
    return ans


def ink_edges(loops,y,boxes,light):
    """Fit the smear length on oriented ink gradients, never by the alleged shift.

    Balance derivative axes individually. Opposite spatial samples are scored
    independently. Edge polarity is fixed by the artwork, not chosen by a peak.
    """
    if not loops:
        return {}
    pts=np.vstack(loops)
    if not np.isfinite(pts).all() or np.max(abs(pts))>1.e5:
        return {}
    low,high=np.floor(pts.min(0)).astype(int),np.ceil(pts.max(0)).astype(int)
    w,h=high-low+1
    if min(w,h)<9 or w*h>270000 or (low<5).any() or (high>[1914,1074]).any():
        return {}
    pad=5
    origin=low-pad
    r=min(30,int(min(origin[0],1919-high[0]-pad)))
    t=min(19,int(min(origin[1],1079-high[1]-pad)))
    if min(r,t)<4:
        return {}
    W,H=w+2*pad,h+2*pad
    if footprint(((low+high)/2)[None],(high-low)*.5+3,boxes)[0]:
        return {}
    raw=np.zeros((3*H,3*(W+46)),np.uint8)
    cv2.fillPoly(raw,[np.rint(((loop-origin+[23,0])*3+1)*8).astype(np.int32) for loop in loops],255,shift=3)
    film=cv2.resize(raw,(W+46,H),interpolation=cv2.INTER_AREA).astype('f')
    if not light:
        film=-film
    x,y0=origin
    native=y[y0-t:y0+H+t,x-r:x+W+r].astype('f')
    def grad(a):
        b=cv2.GaussianBlur(a,(7,7),1.35)
        return (cv2.Sobel(b,cv2.CV_32F,1,0),cv2.Sobel(b,cv2.CV_32F,0,1))
    photo=grad(native)
    yy,xx=np.indices((H,W))
    masks=[((yy//8+xx//8)%2==j).astype('f') for j in (0,1)]
    answer={}
    for j,mask in enumerate(masks):
        mask[:2]=mask[-2:]=0
        mask[:,:2]=mask[:,-2:]=0
        bands=[None,None]
        for z in (0,1):
            energy=dot(photo[z]**2,mask)
            bands[z]=np.sqrt(np.maximum(energy,(6.*mask.sum())))
        scores=[]
        for size in (1,7,13,19,25,31,37,43):
            grad_model=grad(cv2.blur(film,(size,1)))
            total=0.
            for z in (0,1):
                model=grad_model[z][:,23:23+W]*mask
                power=np.sum(model*model)
                if power<mask.sum()*8**2:
                    break
                total+=dot(photo[z],model)/np.sqrt(power)/bands[z]*.5
            else:
                result=peak(total,r,t,max(6,size//4))
                if result:
                    scores.append((*result,size))
        if not scores:
            continue
        x1,y1,score,gap,width=max(scores,key=lambda s:s[2])
        answer.update({f"blur_score{j}":score,f"blur_gap{j}":gap,f"length{j}":width})
        if not (.55<=score<=1.001 and gap>.08):
            continue
        if any(np.hypot(a-x1,b-y1)>1.6 and sc>=score-.035 for a,b,sc,_,_ in scores):
            continue
        if footprint(((low+high)/2+[x1,y1])[None],(high-low)*.5+3,boxes)[0]:
            continue
        answer.update({f"bx{j}":x1,f"by{j}":y1})
    return answer


def reflected(image,boxes,conic):
    """Area of dark ink integrated across the whole projected height.

    A symmetric width change moves the two shoulders apart. Reflection estimates
    their centre without assuming a radius correction. Use a second estimate from
    matching the upper/lower gradients of the arcs under point reflection.
    """
    cx,cy,a,b,tilt=conic
    if not (65<a<1450 and 6<b<420):
        return {}
    dx=int(min(74,max(22,.17*a)))
    dy=int(min(19,max(9,.35*b)))
    w=int(a*1.3)
    h=int(b*1.5+8)
    u=np.arange(-w,w+1)
    v=np.arange(-h,h+1)
    x,y=np.meshgrid(u,v)
    p=np.stack([x+cx,cy+y+tilt/a*x],axis=2).astype('f')
    gray=cv2.remap(image,p,None,cv2.INTER_LINEAR).astype('f')
    valid=(gray>103)&(gray<244)
    for x0,y0,x1,y1 in boxes:
        valid &= ~((p[:,:,0]>=x0-3)&(p[:,:,0]<=x1+3)&(p[:,:,1]>=y0-3)&(p[:,:,1]<=y1+3))
    gray=cv2.GaussianBlur(gray,(5,5),1.1)
    mask=cv2.erode(valid.astype('uint8'),np.ones((3,3),np.uint8)).astype('f')
    out={}
    # Independent one-dimensional marginal: remove the local light falloff
    # using two distant ice shoulders, then integrate the central strip.
    pad=max(4,int(.18*b))
    high,low=np.median(gray[:pad],0),np.median(gray[-pad:],0)
    value=.5*(high+low)-gray[pad:-pad].mean(0)
    good=(mask.min(0)>0)&(abs(high-low)<12.)
    begin=int(.34*a)
    cols=np.arange(begin,w+1)
    shifts=np.arange(-dx,dx+1)
    left=w+shifts[:,None]-cols
    right=w+shifts[:,None]+cols
    keep=(left>=0)&(right<=2*w)
    left=left.clip(0,2*w)
    right=right.clip(0,2*w)
    keep &= good[left]&good[right]
    count=keep.sum(1)
    def norm(z):
        wt=keep/np.maximum(1,count[:,None])
        t=cols-np.sum(cols*wt,axis=1,keepdims=True)
        z=z-(z*wt).sum(1,keepdims=True)
        z-=t*(z*t*wt).sum(1,keepdims=True)/np.maximum(1,(t*t*wt).sum(1,keepdims=True))
        return z*np.sqrt(wt)
    l,r=norm(value[left]),norm(value[right])
    std=np.sqrt((l*l).sum(1)*(r*r).sum(1))
    q=(l*r).sum(1)/np.maximum(std,1.e-6)
    q[(count<.53*len(cols))|(std<.52)|((keep&(cols>1.02*a)).sum(1)<.055*a)]=-1
    j=int(q.argmax())
    margin=q[j]-q[abs(shifts-shifts[j])>max(7,.055*a)].max()
    out.update(area_score=float(q[j]),area_gap=float(margin),area_n=int(count[j]))
    if 0<j<2*dx and q[j]>.80 and margin>.038 and min(q[j-1],q[j+1])>.65:
        out["area"]=float(shifts[j]+np.clip(.5*(q[j+1]-q[j-1])/max(1.e-6,2*q[j]-q[j-1]-q[j+1]),-.5,.5))
    # Two-dimensional registration after differentiating transversely.
    # Background and spatial variation of ice brightness have little effect.
    a0=max(begin,2*dx+1)
    a1=w
    b0=int(b*1.21+3)
    if b0+2*dy>h:
        b0=h-2*dy
    if b0<.76*b:
        return out
    z=cv2.GaussianBlur(gray,(9,7),1.6)
    grad=cv2.Sobel(z,cv2.CV_32F,0,1)*mask
    sel=np.s_[h-b0:h+b0+1,w-a1:w-a0+1]
    alt=np.s_[h-b0-2*dy:h+b0+2*dy+1,w+a0-2*dx:w+a1+2*dx+1]
    m=mask[sel][::-1,::-1].copy()
    l=-grad[sel][::-1,::-1].copy()
    # Off-frame halo is explicitly invalid, never an observed black border.
    n=np.pad(mask,((0,0),(0,2*dx)))[alt]
    r=np.pad(grad,((0,0),(0,2*dx)))[alt]
    power=dot(r*r,m)*dot(n,l*l)
    quality=dot(r,l)/np.sqrt(np.maximum(1.,power))
    overlap=dot(n,m)
    quality[(overlap<.48*m.size)|(power<(overlap*4.)**2)]=-1
    hit=peak(quality,2*dx,2*dy,int(max(13,.09*a)))
    if hit:
        x,y,score,gap=hit
        out.update(arc_score=score,arc_gap=gap,arc_y=y*.5)
        if .67<=score<=1.001 and gap>.04:
            out["arc"]=.5*x
    return out


def circle(f,c,i,key,image,boxes):
    p = c.project(f.core,np.full(192,i),f.exact(key,np.arange(192)/192.))
    if p["status"].any():
        return {}
    ellipse=ring.conic(p["uv"])
    if ellipse is None:
        return {}
    return dict(symmetry(image,boxes,ellipse),**reflected(image,boxes,ellipse))


def split_readings(values,x,minimum=3):
    out = {}
    # Alternating horizontal stations cover the same field without copying a point.
    order = np.argsort(x)
    for j in (0,1):
        ids = order[j::2]
        out[f"n{j}"]=len(ids)
        if len(ids)>=minimum and np.ptp(x[ids])>=55.:
            v = values[ids]
            out[f"spread{j}"]=float(np.median(abs(v-np.median(v))))
            if out[f"spread{j}"]<=2.0:
                out[f"x{j}"]=float(np.median(v))
    return out


def board(f,c,unit,i,planes,boxes,grid,end_sign):
    frame,s,uv,slope = grid
    sel = np.flatnonzero(frame==i)
    out = {}
    for j, name in enumerate(("top","bottom")):
        sig = rail.SIGNS[j]
        yx = uv[sel,j]
        half = np.c_[np.full(len(sel),11.),75.+8*abs(slope[sel,j])]
        mid = yx+[0,sig*24]
        keep = ((mid>=half)&(mid+half<[1920,1080])).all(1)&~footprint(mid,half,boxes)
        ids = sel[keep]
        if not len(ids):
            continue
        u = uv[ids,j]
        base = u[:,None,:]+rail.X[None,:,None]*np.c_[np.ones(len(u)),slope[ids,j]][:,None,:]
        scan = base[:,:,None]+sig*np.stack([rail.U*0,rail.U],1)[None,None]
        grid_uv = scan.astype("f").reshape(-1,len(rail.U),2)
        raw = np.stack([cv2.remap(p,grid_uv if k==0 else (grid_uv-.5)*.5,None,cv2.INTER_LINEAR)
                        for k,p in enumerate(planes)],1).reshape(len(ids),3,3,len(rail.U))
        hit=rail.detector(raw,not j,uv[ids,1,1]-uv[ids,0,1])
        use=hit["valid"] & ~hit["dual"]
        val=sig*hit["values"][:,0]
        x=u[:,0]
        out[name]=split_readings(val[use],x[use])
        if j==0 and end_sign:
            xyz=f.exact(f.keys[rail.rails(f)[0]],s[ids])
            near=use & np.isclose(end_sign*xyz[:,0],f.board[0],rtol=0,atol=1.e-8)
            out["top_dy"]=split_readings(val[near],x[near],5)
            slope_read={}
            for h in (0,1):
                seq=np.flatnonzero(near)
                seq=seq[np.argsort(x[seq])][h::2]
                if len(seq)>=12 and np.ptp(x[seq])>=230:
                    a,b=np.array_split(seq,3)[::2]
                    slope_read[f"x{h}"]=float(np.median(val[b])-np.median(val[a]))
                    slope_read[f"n{h}"]=len(seq)
            out["top_slope"]=slope_read
    return out


def ice(f,c,i,q,lookup,planes,hide,targets):
    """Fresh vertical profiles on two interleaved sets of native x columns."""
    out={}
    ids=np.flatnonzero(q["frame"]==i)
    if not len(ids):
        return out
    pixels=planes[0]
    for j in (0,1):
        columns={}
        for pid in np.unique(q["pid"][ids]):
            label=str(q["labels"][pid])
            if label not in targets:
                continue
            portion=ids[q["pid"][ids]==pid]
            x=gr.X[q["col"][portion]]+(-22 if not j else 22)
            t=np.full(len(x)*2,i)
            _,yy,g,ok=gr.at_x(f,c,lookup[label],t,np.repeat(x,2),
                               q["station"][portion].ravel(),iterations=5)
            rows=yy.reshape(-1,2)
            tilt=g.reshape(-1,2)
            good=(ok&(abs(g)<.13)&(yy>235)&(yy<1056)).reshape(-1,2).all(1)
            is_ring=pid>=int(q["stripes"])
            if is_ring:
                good &= (np.diff(rows,axis=1)[:,0]>21)&(np.diff(rows,axis=1)[:,0]<140)
            if not good.any():
                continue
            x,rows,tilt=x[good],rows[good],tilt[good]
            good=~footprint(np.c_[x,rows.mean(1)],np.c_[np.full(len(x),7.),np.ptp(rows,axis=1)/2+24.],hide)
            x,rows,tilt=x[good],rows[good],tilt[good]
            if not len(x):
                continue
            # Shear a narrow stripe with the predicted tangent. Two signed edge
            # maxima must agree on a width without a closer-to-zero preference.
            off=np.arange(-25,26)
            u=np.arange(-7,8)
            y=rows[:,:,None,None]+off[None,None,:,None]+tilt[:,:,None,None]*u
            grid=np.stack([np.broadcast_to(x[:,None,None,None]+u,y.shape),y],axis=-1)
            z=cv2.remap(pixels,grid.astype('f').reshape(-1,len(u),2),None,cv2.INTER_LINEAR)
            z=z.reshape(len(x),2,len(off),len(u)).mean(3).astype('f')
            z=cv2.GaussianBlur(z.reshape(-1,len(off)),(9,1),1.4).reshape(z.shape)
            strength=np.gradient(z,axis=2)*np.array([-1,1])[None,:,None]
            width=off[None,:]-off[:,None]
            valid=(abs(width)<=5) if is_ring else ((width>=4)&(width<=18))
            score=np.minimum(strength[:,0,:,None],strength[:,1,None,:])+.17*(strength[:,0,:,None]+strength[:,1,None,:])
            score[:,~valid]=-np.inf
            a,b=np.unravel_index(score.reshape(len(x),-1).argmax(1),valid.shape)
            pair=np.c_[a,b]
            idx=np.arange(len(x))[:,None], np.arange(2)[None,:]
            v=strength[(*idx,pair)]
            l=strength[(*idx,np.maximum(pair-1,0))]
            r=strength[(*idx,np.minimum(pair+1,len(off)-1))]
            good=((pair>1)&(pair<49)&(v>=.55)&(v>=l)&(v>=r)).all(1)
            delta=off[pair]+np.clip(.5*(r-l)/np.maximum(1.e-7,2*v-l-r),-.5,.5)
            # Rival pairs are not reliable measurements.
            alt=score.copy()
            alt[(abs(off[None,:,None]-off[a,None,None])<4)&(abs(off[None,None,:]-off[b,None,None])<4)] = -np.inf
            good &= alt.max((1,2))<.93*score.max((1,2))
            for name,v in (("far",delta[:,0]),("near",delta[:,1])) if is_ring else (("centre",delta.mean(1)),):
                target=out.setdefault(label+"/"+name,{})
                target[f"n{j}"]=int(good.sum())
                if good.sum()>=3 and np.ptp(x[good])>=90:
                    md=np.median(v[good])
                    if np.median(abs(v[good]-md))<=1.75:
                        target[f"x{j}"]=float(md)
                if not is_ring:
                    columns[label]=dict(zip(x[good],v[good]))
        for l0,v0 in columns.items():
            for l1,v1 in columns.items():
                if l0==l1:
                    continue
                both=sorted(v0.keys() & v1.keys())
                if len(both)>=3 and np.ptp(both)>=120:
                    delta=[v0[k]-v1[k] for k in both]
                    out.setdefault(l0+"/"+l1,{})[f"x{j}"]=float(np.median(delta))
    return out


def close_ice(w,f,c,i,pose,inventory,planes,hide):
    inv=inventory
    site=obs.sites(f,c,i,inv,pose)
    if site is None:
        return {}
    ids,uv,normal,_=site
    flags,stats=obs.profile(planes,ids,uv,normal,inv,hide)
    obs.wide_profiles(planes,ids,uv,normal,inv,hide,flags,stats)
    obs.corroborate(flags,stats,ids,uv,normal,inv)
    pick=np.flatnonzero((flags==0)&np.isin(inv["family"][ids],[0,1,2,6])&(abs(normal[:,1])>.7))
    if not len(pick):
        return {}
    codes=ids[pick]
    zone=side.depth_bins(w,f,c,np.full(len(codes),i),inv["path"][codes],inv["station"][codes])
    pick=pick[zone==0]
    return split_readings(stats[pick,0]*normal[pick,1],uv[pick,0])
