"""Locate filmed steel fragments from boot pixels without using the predicted blade direction."""
import numpy as np
import cv2

from .action_clip_input import _official_frames, _sha256
from .programme_rail_appearance import data, train, strips, score
from .programme_seed import read_binding, write_packet, log


def proposals(gray,mask,roi,marks,ankle,detector,tree,*,use_toe_axis=True):
    """An exterior, length-supported ridge adjacent to the observed leather."""
    yy,xx=np.nonzero(mask)
    if len(xx)<25:return []
    origin=roi[:2];spacing=roi[2]/mask.shape[0]
    material=origin+(np.c_[xx,yy]+.5)*spacing-.5
    low,high=np.quantile(material,[.008,.992],axis=0)
    span=max(high-low)
    if span<22:return []
    lo=np.maximum(0,np.floor(low-.32*span).astype(int));hi=np.minimum(gray.shape[::-1],np.ceil(high+.32*span).astype(int))
    patch=gray[lo[1]:hi[1],lo[0]:hi[0]]
    if min(patch.shape)<16:return []
    a,b=np.percentile(patch,[4,96])
    if b-a<7:return []
    enhanced=np.clip((patch.astype(float)-a)*220/(b-a)+12,0,255).astype('uint8')
    lines=detector.detect(enhanced)[0]
    if lines is None:return []
    segments=lines[:,0].reshape(-1,2,2)+lo
    length=np.linalg.norm(np.diff(segments,axis=1)[:,0],axis=1)
    segments=segments[(length>max(7,.15*span))&(length<span*1.55)]
    if not len(segments):return []
    toe=marks[:2,:2].mean(0);heel=marks[2,:2]
    raw_axis=toe-heel;raw_length=np.linalg.norm(raw_axis)
    if use_toe_axis and raw_length<max(13,.26*span):return []
    cand=[]
    for seg in segments:
        mid=seg.mean(0);axis=seg[1]-seg[0];length=np.linalg.norm(axis);axis/=length
        if axis@raw_axis<0:axis=-axis
        if use_toe_axis and axis@raw_axis/raw_length<.40:continue
        normal=np.array([-axis[1],axis[0]])
        if normal@(mid-ankle)<0:normal=-normal
        near=(material-mid)@normal;along=(material-mid)@axis
        start,end=np.quantile(along,[.009,.991])
        width=end-start
        if width<.36*span or max(start,-end)>.12*span:continue
        if abs((start+end)/2)>.61*width:continue
        outside=-np.quantile(near,.965)
        # The mask may include metal, or just leather above the metal.
        if outside<-.105*span or outside>.165*span:continue
        if (mid-ankle)@normal<.19*span:continue
        # The projected runner lies close to the lower part of the boot.
        # Reject ice lines that only pass next to one projecting toe.
        lower=(near>-.38*span)&(near<.11*span)
        if lower.sum()<12:continue
        l,r=np.quantile(along[lower],[.015,.985])
        if r-l<.44*width:continue
        supports=np.linspace(-.35,.35,4)*length
        proximity=np.array([np.linalg.norm(material-mid-c*axis,axis=1).min() for c in supports])
        if np.quantile(proximity,.75)>max(4,.135*span):continue
        strength=min(1,length/(.74*width))
        spatial=np.exp(-.5*(max(-outside,0)/(.080*span)+max(outside-.18*span,0)/(.11*span))**2)
        ends=np.stack((mid+min(l,-length*.48)*axis,mid+max(r,length*.48)*axis))
        cand.append((seg,axis,normal,width,strength*spatial,length,ends))
    if not cand:return []
    seg=np.stack([c[0] for c in cand]);pix=score(tree,strips(gray,seg,ankle,span))
    result=[]
    for c,appearance in zip(cand,pix):
        seg,axis,normal,width,spatial,length,ends=c;mid=seg.mean(0)
        # Check the contrast along the detected line in the original RGB luma.
        # CLAHE-like scaling above is only used for proposing segments.
        t=np.linspace(.15,.85,9)[:,None];xy=seg[0]+t*(seg[1]-seg[0])
        y=np.stack([xy+d*normal for d in (-3.,-1.,0.,1.,3.)])
        vals=cv2.remap(gray,y[:,:,0].astype('f'),y[:,:,1].astype('f'),cv2.INTER_LINEAR).astype(float)
        contrast=np.median(vals.max(0)-vals.min(0))
        quality=spatial*(.46+.54*appearance)*np.clip((contrast-1.8)/9,0,1)
        if quality<.19:continue
        result.append((quality,np.stack((mid-.5*length*axis,mid+.5*length*axis)),width,ends))
    return sorted(result,key=lambda x:-x[0])[:4]


def measure(reg,out,path,materials,events,mask_path,evidence):
    rec,pts,starts,shots=read_binding(reg);source=rec['source']['sha256']
    x,y,_=data(reg,out,path,materials,events);tree=train(x,y);lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    with np.load(mask_path) as z,np.load(evidence) as d:
        if str(z['source_sha256'])!=source or str(d['source_sha256'])!=source:raise ValueError('Wrong filmed shoe')
        np.testing.assert_array_equal(z['pts'],pts);np.testing.assert_array_equal(d['pts'],pts)
        bits,rois=z['mask_bits'],z['roi'];bw=d['bound_weight'];raw=d['photo']
    line=np.zeros((len(pts),2,2,2));ends=np.zeros_like(line);quality=np.zeros((len(pts),2));cv2.setNumThreads(2)
    for shot,a,b in zip(shots,starts[:-1],starts[1:]):
        history=[[],[]]
        for k,(stamp,img) in enumerate(_official_frames(rec['source']['path'],pts[a:b])):
            i=a+k
            if pts[i]!=stamp:raise ValueError('Wrong source exposure')
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            for s in (0,1):
                options=[]
                if bw[i,s]>.12:
                    foot=raw[i,17+3*s:20+3*s];ankle=raw[i,15+s,:2]
                    if np.isfinite(foot).all() and np.isfinite(ankle).all():
                        options=proposals(gray,np.unpackbits(bits[i,s],axis=1),rois[i,s],foot,ankle,lsd,tree)
                history[s].append(options)
        for s,options in enumerate(history):
            # Compare directions across nearby photographed exposures to reject
            # isolated sole, board and ice-scratch segments.
            for k,candidates in enumerate(options):
                best=0.
                for q,segment,width,extent in candidates:
                    axis=segment[1]-segment[0];axis/=np.linalg.norm(axis)
                    matches=[]
                    for h in range(max(0,k-2),min(len(options),k+3)):
                        if h==k:continue
                        other=[]
                        for q2,seg2,_,_ in options[h]:
                            u=seg2[1]-seg2[0];u/=np.linalg.norm(u)
                            ang=abs(np.cross(axis,u))
                            normal=np.array([-axis[1],axis[0]])
                            move=(seg2.mean(0)-segment.mean(0))-(raw[a+h,15+s,:2]-raw[a+k,15+s,:2])
                            other.append(q2*np.exp(-.5*(ang/.16)**2-.5*(move@normal/max(5,width*.12))**2))
                        matches.append(max(other,default=0.))
                    support=np.mean(sorted(matches,reverse=True)[:2]) if matches else 0.
                    merit=q*(.30+.70*min(1,support/.45))
                    if merit>best:best=merit;line[a+k,s]=segment;ends[a+k,s]=extent
                quality[a+k,s]=np.clip((best-.29)/.38,0,1)
        log(out,'shoe_rgb_independent_direction',shot=str(shot),located=int((quality[a:b]>.2).sum()))
    file=path.with_suffix('')/'filmed_rail_extents.npz'
    write_packet(file,pts=pts,line=line,extent=ends,quality=quality,source_sha256=source,mask_sha256=_sha256(mask_path),
                 search_parent_sha256=_sha256(path),training_steel_sha256=_sha256(materials))
    return file


def track_ends(reg,out,reference,mask_path,evidence,read_files):
    """Transport only labelled steel endpoints using forward/backward boot texture."""
    from .programme_photo_motion import material_reads
    rec,clock,starts,shots=read_binding(reg);source=rec['source']['sha256']
    with np.load(mask_path) as z,np.load(evidence) as d:
        if str(z['source_sha256'])!=source or str(d['source_sha256'])!=source:raise ValueError('Wrong boot source')
        np.testing.assert_array_equal(clock,z['pts']);np.testing.assert_array_equal(clock,d['pts'])
        bits,rois=z['mask_bits'],z['roi'];quality=d['bound_weight'];shot=d['shots']
        frames,sides,pairs,full,_=material_reads(read_files,clock,shot,source,d['pixel'][:,-12:].reshape(-1,2,6,2))
    rows=sorted(((int(i),int(s),pair) for i,s,pair,ok in zip(frames,sides,pairs,full) if ok and quality[i,s]>.20),
                key=lambda r:(r[0],r[1]))
    ends=np.zeros((len(clock),2,2,2));weight=np.zeros((len(clock),2));anchor=np.full((len(clock),2),-1)
    cv2.setNumThreads(2)
    def transport(left,right,box0,box1,material,rail):
        # Both images use the same original-pixel rectangle, including camera motion.
        a=np.maximum(0,np.floor(np.minimum(box0[:2],box1[:2])-6).astype(int))
        b=np.minimum(left.shape[::-1],np.ceil(np.maximum(box0[:2]+box0[2],box1[:2]+box1[2])+6).astype(int))
        if min(b-a)<15:return
        p=left[a[1]:b[1],a[0]:b[0]];q=right[a[1]:b[1],a[0]:b[0]]
        h,w=p.shape;u=np.floor((np.arange(w)+a[0]+.5-box0[0])*material.shape[1]/box0[2]).astype(int)
        v=np.floor((np.arange(h)+a[1]+.5-box0[1])*material.shape[0]/box0[2]).astype(int)
        mask=((u>=0)&(u<material.shape[1]))[None]&((v>=0)&(v<material.shape[0]))[:,None]
        mask=mask&material[v.clip(0,material.shape[0]-1)[:,None],u.clip(0,material.shape[1]-1)].astype(bool)
        points=cv2.goodFeaturesToTrack(p,60,.014,2.5,mask=mask.astype('uint8'),blockSize=3)
        if points is None or len(points)<7:return
        args=dict(winSize=(17,17),maxLevel=3,criteria=(3,22,.02))
        dst,ok,_=cv2.calcOpticalFlowPyrLK(p,q,points,None,**args)
        back,ok2,_=cv2.calcOpticalFlowPyrLK(q,p,dst,None,**args)
        valid=ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(points-back,axis=2)[:,0]<.85)
        x,y=points[valid,0],dst[valid,0]
        if len(x)<7:return
        transform,keep=cv2.estimateAffine2D(x,y,ransacReprojThreshold=1.7,maxIters=500)
        if transform is None or keep.sum()<6:return
        keep=keep[:,0].astype(bool)
        if np.linalg.det(transform[:,:2])<=0:return
        values=np.linalg.svd(transform[:,:2],compute_uv=False)
        if values[0]>1.30 or values[1]<.71:return
        xy=rail-a
        span=np.linalg.norm(xy[1]-xy[0]);axis=(xy[1]-xy[0])/max(1,span)
        if np.ptp(x[keep]@axis)<.34*span:return
        # Do not infer an entire rocking or turning blade from two corners at its cuff.
        gap=np.linalg.norm(x[keep,None]-xy[None],axis=2).min(0)
        if gap.max()>max(11,.52*span):return
        error=np.median(np.linalg.norm(x[keep]@transform[:,:2].T+transform[:,2]-y[keep],axis=1))
        trust=min(1,keep.sum()/15)*np.exp(-.5*(error/1.1)**2)*np.exp(-.5*(gap.max()/max(9,.40*span))**2)
        return xy@transform[:,:2].T+transform[:,2]+a,trust
    for name,lo,hi in zip(shots,starts[:-1],starts[1:]):
        seeds=[r for r in rows if lo<=r[0]<hi]
        wanted=sorted({k for i,_,_ in seeds for k in range(max(lo,i-8),min(hi,i+9))})
        for group in np.split(wanted,np.where(np.diff(wanted)>1)[0]+1):
            if not len(group):continue
            images={}
            for i,(stamp,im) in zip(group,_official_frames(rec['source']['path'],clock[group]),strict=True):
                if stamp!=clock[i]:raise ValueError('Steel tracing source clock differs')
                images[int(i)]=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            for i,s,pair in seeds:
                if i not in images:continue
                for sign in (-1,1):
                    value=pair.copy();trust=1.
                    for k in range(1,9):
                        j=i+sign*k;last=j-sign
                        if j not in images or quality[j,s]<.16:break
                        obs=transport(images[last],images[j],rois[last,s],rois[j,s],np.unpackbits(bits[last,s],axis=1),value)
                        if obs is None:break
                        value,q=obs;trust=min(trust,q)*.93
                        if trust<.20:break
                        if trust>weight[j,s]:ends[j,s]=value;weight[j,s]=trust;anchor[j,s]=i
        log(out,'native_traced_steel_ends',shot=str(name),samples=int((weight[lo:hi]>0).sum()))
    path=reference.with_suffix('')/'traced_source_endpoints.npz'
    write_packet(path,pts=clock,ends=ends,weight=weight,anchor=anchor,source_sha256=source,
                 reads_sha256=[_sha256(f) for f in read_files],mask_sha256=_sha256(mask_path))
    return path
