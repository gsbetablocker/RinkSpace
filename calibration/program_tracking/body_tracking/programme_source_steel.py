"""Read native steel ridges in oriented searches around reprojected rigid blades."""
import cv2
import numpy as np
from scipy.ndimage import median_filter

from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet,log


def observation(grey, rail, other, ankle):
    tail,mid,tip=rail
    vector=tip-tail
    length=np.linalg.norm(vector)
    if length<13 or np.linalg.norm(mid-other)<.46*length:
        return None
    if (rail[:,0]<3).any() or (rail[:,0]>1916).any() or (rail[:,1]<3).any() or (rail[:,1]>1076).any():
        return None
    tangent=vector/length;normal=np.array([-tangent[1],tangent[0]])
    if (mid-ankle)@normal<0:normal=-normal
    radius=np.clip(length*.19,5,23)
    offsets=np.linspace(-radius,radius,23)
    slope=np.linspace(-.22,.22,7)
    u=np.linspace(.12,.88,17)
    curve=np.stack([np.interp(u,[0,.5,1],axis) for axis in rail.T],1)
    along=(u-.5)*length
    trial=curve[None,None]+(offsets[None,:,None]+slope[:,None,None]*along)[...,None]*normal
    width=np.clip(length*.023,1.1,3.1)
    bands=np.array([-2.8,-1,0,1,2.8])*width
    coords=trial[:,:,:,None,:]+bands[None,None,None,:,None]*normal
    data=cv2.remap(grey,coords[...,0].reshape(-1,85).astype('float32'),coords[...,1].reshape(-1,85).astype('float32'),
                   cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(*trial.shape[:3],5).astype(float)
    inside,near,center,far,outside=data.transpose(3,0,1,2)
    # Both dark steel and silver speculars occur on ice. Require a spatially
    # coherent stripe distinct from pixels on both sides. A broad boot edge alone has low response.
    dark=np.minimum(inside-center,outside-center)*.65+.35*((inside+outside)*.5-center)
    light=np.minimum(center-inside,center-outside)*.65+.35*(center-(inside+outside)*.5)
    dark=np.minimum(dark,50);light=np.minimum(light,50)
    def score(x):return np.median(x,axis=2)*.55+np.quantile(x,.28,axis=2)*.27+np.mean(x,axis=2)*.18
    evidence=np.maximum(score(dark),.80*score(light))
    rating=evidence-2.8*(offsets/radius)**2-1.8*(slope[:,None]/.22)**2
    a,b=np.unravel_index(rating.argmax(),rating.shape)
    if evidence[a,b]<5 or rating[a,b]-np.median(rating)<2.8:return None
    return offsets[b],slope[a],min(1.,evidence[a,b]/23),normal,length


def run(reg,out,path):
    rec,clock,offsets,names=read_binding(reg);curves=np.zeros((len(clock),2,5,2));w=np.zeros((len(clock),2))
    cv2.setNumThreads(1)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        pts=clock[lo:hi]
        with np.load(path.with_suffix('')/(name+'.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts']);pred=z['skate6_uv'][:,:,3:];ank=z['joint55_uv'][:,[7,8]]
        opts=np.zeros((len(pts),2,6))
        for i,(stamp,image) in enumerate(_official_frames(rec['source']['path'],pts)):
            if stamp!=pts[i]:raise ValueError('Source steel clock mismatch')
            grey=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            for foot in (0,1):
                found=observation(grey,pred[i,foot],pred[i,1-foot,1],ank[i,foot])
                if found is not None:
                    d,s,q,n,L=found;opts[i,foot]=[d,s,q,*n,L]
        for foot in (0,1):
            vals=opts[:,foot];offset,slope,quality,nx,ny,length=vals.T
            valid=quality>0
            if not valid.any():continue
            other=np.arange(len(pts));vf=np.flatnonzero(valid)
            # Suppress an isolated glint that does not track the same steel in
            # nearby original exposures. Keep the selected native positions.
            d0=median_filter(np.interp(other,vf,offset[valid]),5,mode='nearest')
            s0=median_filter(np.interp(other,vf,slope[valid]),5,mode='nearest')
            quality=quality*np.exp(-.5*((offset-d0)/(2.8+.045*length))**2-.5*((slope-s0)/.14)**2)
            w[lo:hi,foot]=np.where(quality>.16,quality,0)
            for i in vf:
                u=np.linspace(.16,.84,5);original=pred[i,foot]
                points=np.stack([np.interp(u,[0,.5,1],v) for v in original.T],1)
                curves[lo+i,foot]=points+(offset[i]+slope[i]*(u-.5)*length[i])[:,None]*[nx[i],ny[i]]
        log(out,'source_steel_profile',shot=name,detected=int(np.count_nonzero(w[lo:hi])))
    write_packet(path.with_suffix('')/'source_steel.npz',pts=clock,curve=curves,quality=w,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])


def fragments(reg,out,path):
    """Compete for distinct native line segments on two partially overlapping skates."""
    rec,clock,offsets,names=read_binding(reg);curve=np.zeros((len(clock),2,5,2));quality=np.zeros((len(clock),2))
    detector=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD);cv2.setNumThreads(1)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(path.with_suffix('')/(name+'.npz')) as z:boots=z['skate6_uv'];pts=z['pts']
        np.testing.assert_array_equal(pts,clock[lo:hi]);choices=[[],[]]
        for i,(pt,img) in enumerate(_official_frames(rec['source']['path'],pts)):
            for f in (0,1):
                boot=boots[i,f];rail=boot[3:];centre=rail[1];toeheel=(boot[1]+boot[2])/2
                fore=rail[2]-rail[0];length=float(np.linalg.norm(fore))
                extent=np.clip(max(length,1.1*np.linalg.norm(boot[0]-centre)),12,230)
                lower=np.floor(centre-[extent*.84,extent*.84]).clip([0,0],[1919,1079]).astype(int)
                upper=np.ceil(centre+[extent*.84,extent*.84]).clip([0,0],[1919,1079]).astype(int)
                empty=(np.zeros((2,2)),0.,np.zeros(4))
                if min(upper-lower)<12 or length<10:
                    choices[f].append([empty]);continue
                roi=cv2.cvtColor(img[lower[1]:upper[1]+1,lower[0]:upper[0]+1],cv2.COLOR_BGR2GRAY)
                found=detector.detect(roi)[0]
                if found is None:choices[f].append([empty]);continue
                lines=found.reshape(-1,2,2)+lower
                delta=lines[:,1]-lines[:,0];size=np.linalg.norm(delta,axis=1)
                axis=fore/max(length,.1);n=np.array([-axis[1],axis[0]])
                if n@(centre-boot[0])<0:n=-n
                mid=lines.mean(1);d=mid-centre
                lin=delta/size[:,None].clip(.01);cos=(lin@axis)
                distance=abs(d@n);along=abs(d@axis)
                ok=(abs(cos)>.53)&(distance<.42*extent)&(along<.65*extent)&(size>max(5,extent*.085))&(size<1.65*extent)
                if not ok.any():choices[f].append([empty]);continue
                lin=lin[ok];lines=lines[ok];size=size[ok];mid=mid[ok];cos=cos[ok];distance=distance[ok];along=along[ok]
                lin*=np.where(cos<0,-1,1)[:,None]
                signed=np.stack((-lin[:,1],lin[:,0]),1);signed*=np.where((signed*n).sum(1)<0,-1,1)[:,None]
                # Prefer material outside the sole, with locally quiet background
                # beyond its outer edge. A shoe-surface seam has texture on both sides.
                sample=lines[:,:1]+(lines[:,1:]-lines[:,:1])*np.linspace(.14,.86,7)[None,:,None]
                band=np.clip(extent*.026,1.5,3.4)
                coords=sample[:,:,None,:]-lower+signed[:,None,None,:]*(np.array([-3,-1,0,1,3,5])*band)[None,None,:,None]
                gray=cv2.remap(roi,coords[...,0].reshape(-1,42).astype('float32'),coords[...,1].reshape(-1,42).astype('float32'),
                               cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,7,6).astype(float)
                contrast=np.median(np.ptp(gray[:,:,:5],axis=2),axis=1)
                quiet=np.median(abs(gray[:,:,4]-gray[:,:,5]),axis=1)
                outside=(mid-toeheel)@n
                score=(.52*np.minimum(size/extent,.80)+.62*np.minimum(contrast/30,1.5)
                       -.36*np.minimum(quiet/18,1.8)+.55*np.clip(outside/(.18*extent),-1.5,1.1)
                       -.48*distance/(.32*extent)-.22*along/(.5*extent)-.40*(1-abs(cos)))
                # A segment clearly attached to the other shoe has its own owner.
                other=boots[i,1-f,3:];dd=other[2]-other[0]
                alpha=((mid-other[0])@dd)/(dd@dd+.01)
                away=np.linalg.norm(mid-(other[0]+alpha.clip(0,1)[:,None]*dd),axis=1)
                score-=1.3*np.clip((distance-away)/(.18*extent),0,1)
                records=[empty]
                for k in np.argsort(score)[-6:]:
                    if score[k]<.22:continue
                    segment=lines[k] if cos[k]>=0 else lines[k,::-1]
                    records.append((segment,score[k]-.64,np.r_[(mid[k]-centre)/extent,lin[k]]))
                choices[f].append(records)
        for f in (0,1):
            tables=choices[f];scores=np.array([x[1] for x in tables[0]]);history=[]
            for before,now in zip(tables[:-1],tables[1:]):
                a=np.stack([x[2] for x in before]);b=np.stack([x[2] for x in now])
                trans=np.linalg.norm(a[:,None,:2]-b[None,:,:2],axis=-1)*2.3+(1-np.abs(a[:,None,2:]*b[None,:,2:]).sum(2).clip(0,1))*.45
                trans[0,:]=.30;trans[:,0]=.30;trans[0,0]=0
                values=scores[:,None]-trans;history.append(values.argmax(0));scores=values.max(0)+[x[1] for x in now]
            k=int(scores.argmax());route=[k]
            for h in history[::-1]:k=int(h[k]);route.append(k)
            for i,k in enumerate(reversed(route)):
                if not k:continue
                segment,score,_=tables[i][k];quality[lo+i,f]=np.clip((score+.18)/.85,0,1)
                curve[lo+i,f]=np.linspace(segment[0],segment[-1],5)
        # Shared or crossing steel: only the uniquely supported visible part can be used.
        both=np.flatnonzero(quality[lo:hi].min(1)>0)
        for i in both:
            a,b=curve[lo+i];dist=np.linalg.norm(a[:,None]-b[None,:],axis=2)
            if max(np.median(dist.min(0)),np.median(dist.min(1)))<4:
                quality[lo+i,np.argmin(quality[lo+i])]=0
        log(out,'partial_visible_rail',shot=name,observations=int((quality[lo:hi]>0).sum()))
    write_packet(path.with_suffix('')/'source_fragments.npz',pts=clock,curve=curve,quality=quality,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])


def boot_flow(reg,out,path):
    """Read the consecutive 2D motion of visible boot texture inside the source mask."""
    rec,clock,offsets,names=read_binding(reg);n=len(clock);cv2.setNumThreads(1)
    affine=np.zeros((n,2,2,3),np.float64);quality=np.zeros((n,2))
    identity=np.eye(2,3);affine[:]=identity
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        with np.load(path.with_suffix('')/(name+'.npz')) as z:boots=z['skate6_uv'];pts=z['pts']
        with np.load(out/'subject_review'/(name+'_wide_mask.npz')) as z:masks=z['mask_bits'];rois=z['roi']
        previous=None
        for i,(stamp,im) in enumerate(_official_frames(rec['source']['path'],pts)):
            grey=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            if i:
                for foot in (0,1):
                    corners=prior_points[foot]
                    if corners is None or len(corners)<5:continue
                    opts=dict(winSize=(21,21),maxLevel=3,criteria=(3,20,.03))
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(previous,grey,corners,None,**opts)
                    back,valid,_=cv2.calcOpticalFlowPyrLK(grey,previous,nxt,None,**opts)
                    good=(ok[:,0]>0)&(valid[:,0]>0)&(np.linalg.norm(back-corners,axis=2)[:,0]<.95)
                    if good.sum()<5:continue
                    A,inliers=cv2.estimateAffinePartial2D(corners[good],nxt[good],method=cv2.RANSAC,ransacReprojThreshold=1.8)
                    if A is None or inliers.sum()<5 or inliers.mean()<.6:continue
                    if not .78<np.linalg.norm(A[:,:2],axis=0).mean()<1.28:continue
                    points=corners[good][inliers[:,0]>0,0]
                    if np.linalg.norm(np.ptp(points,axis=0))<8:continue
                    affine[lo+i-1,foot]=A;quality[lo+i-1,foot]=float(inliers.mean())*np.clip(len(points)/12,0,1)
            prior_points=[]
            mask=np.unpackbits(masks[i],axis=-1);roi=rois[i]
            for f in (0,1):
                q=boots[i,f];other=boots[i,1-f];low=np.floor(q.min(0)-7).clip([0,0],[1919,1079]).astype(int)
                hi_xy=np.ceil(q.max(0)+7).clip([0,0],[1919,1079]).astype(int);x,y=low
                if min(hi_xy-low)<7:prior_points.append(None);continue
                xx,yy=np.meshgrid(np.arange(x,hi_xy[0]+1),np.arange(y,hi_xy[1]+1))
                uv=np.stack((xx,yy),axis=-1);coord=np.rint((uv-roi[:2])*len(mask)/roi[2]).astype(int)
                ok=((coord>=0)&(coord<len(mask))).all(2);coord=coord.clip(0,len(mask)-1)
                fg=mask[coord[:,:,1],coord[:,:,0]]*ok
                inside=np.zeros_like(fg,np.uint8);cv2.fillConvexPoly(inside,cv2.convexHull(np.rint(q-low).astype(np.int32)),1)
                inside=cv2.dilate(inside,np.ones((7,7),np.uint8))*fg
                # Ambiguous texture on the other shoe is excluded before tracking.
                cv2.fillConvexPoly(inside,cv2.convexHull(np.rint(other-low).astype(np.int32)),0)
                patch=grey[y:hi_xy[1]+1,x:hi_xy[0]+1]
                corners=cv2.goodFeaturesToTrack(patch,30,.012,3,mask=np.ascontiguousarray(inside,dtype=np.uint8))
                if corners is not None:corners=corners+low.astype(np.float32)
                prior_points.append(corners)
            previous=grey
        log(out,'native_boot_displacement',shot=name,tracked_pairs=int(np.count_nonzero(quality[lo:hi])))
    write_packet(path.with_suffix('')/'source_boot_flow.npz',pts=clock,affine=affine,quality=quality,
                 parameter_sha256=_sha256(path),source_sha256=rec['source']['sha256'])
