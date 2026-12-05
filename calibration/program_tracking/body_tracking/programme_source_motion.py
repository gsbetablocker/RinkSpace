"""Track motion on the native film, including static background and separate blade ends."""
import json
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_seed import write_packet,log


JOINTS=np.array([0,3,9,12,15,16,17,18,19,20,21,1,2,4,5,7,8])


def foreground(roi,bits,points,margin):
    mask=np.unpackbits(bits,axis=1).astype(np.uint8)
    if margin:mask=cv2.dilate(mask,np.ones((margin,margin),np.uint8))
    pix=np.rint((points-roi[:2])*len(mask)/roi[2]).astype(int)
    ok=((pix>=0)&(pix<len(mask))).all(-1)
    pix=pix.clip(0,len(mask)-1)
    return ok & (mask[pix[...,1],pix[...,0]]!=0)


def pixel_step(left,right,nodes,following,roi,bits,roi2,bits2):
    # Neighbouring material samples test whether the motion of each projected
    # joint or skate marker is actually supported by the surrounding pixels.
    scale=.5
    offset=np.array([[0,0],[-1,0],[1,0],[0,-1],[0,1],[-1,-1],[1,-1],[-1,1],[1,1]])
    radius=np.clip(roi[2]*.006,2.5,8.)
    positions=nodes[:,None]+offset*radius
    first=(positions*scale).reshape(-1,1,2).astype('float32')
    kw=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,18,.025))
    reply,valid,err=cv2.calcOpticalFlowPyrLK(left,right,first,None,**kw)
    back,valid2,_=cv2.calcOpticalFlowPyrLK(right,left,reply,None,**kw)
    motion=(reply-first).reshape(len(nodes),-1,2)/scale
    new=reply.reshape(positions.shape)/scale
    good=(valid*valid2).ravel().astype(bool)&(np.linalg.norm((back-first).reshape(-1,2),axis=1)<.8)&(err.ravel()<26)
    good=good.reshape(positions.shape[:-1])
    good&=foreground(roi,bits,positions,3)&foreground(roi2,bits2,new,3)
    good&=((positions>[3,3])&(positions<[1916,1076])&(new>[3,3])&(new<[1916,1076])).all(2)
    # Reject another limb taking over an occluded marker. Small discrepancies
    # remain admissible so a steady, visible blade can correct a jumping model.
    good&=np.linalg.norm(new-following[:,None],axis=-1)<max(22.,roi[2]*.08)
    weights=np.zeros(len(nodes),np.float32);flow=np.zeros((len(nodes),2),np.float32)
    for k in np.flatnonzero(good.sum(1)>=3):
        observed=motion[k,good[k]];centre=np.median(observed,axis=0)
        spread=np.median(np.linalg.norm(observed-centre,axis=1))
        weights[k]=len(observed)/len(offset)*np.exp(-.5*(spread/2.5)**2)
        flow[k]=centre
    return flow,weights


def measure_steps(reg,out,path):
    doc=json.loads(reg.read_text(encoding='utf8'));detail=path.with_suffix('')
    ticks=[];motion=[];weight=[];lag=[];lag_weight=[];cv2.setNumThreads(2)
    for file in sorted(detail.glob('s??.npz')):
        with np.load(file) as z:
            pts=z['pts']
            centres=np.concatenate((z['joint55_uv'][:,JOINTS],z['skate6_uv'].reshape(len(pts),12,2)),1)
        with np.load(out/'subject_review'/(file.stem+'_wide_mask.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts']);roi=z['roi'];bits=z['mask_bits']
        rows=np.zeros_like(centres,dtype='float32');scores=np.zeros(centres.shape[:2],np.float32)
        longer=rows.copy();quality=scores.copy();previous=[]
        for i,(pt,img) in enumerate(_official_frames(doc['source']['path'],pts)):
            grey=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(960,540),interpolation=cv2.INTER_AREA)
            for length,target,conf in ((1,rows,scores),(4,longer,quality)):
                if i<length:continue
                k=i-length
                target[i],conf[i]=pixel_step(previous[-length],grey,centres[k],centres[i],roi[k],bits[k],roi[i],bits[i])
            previous=(previous+[grey])[-4:]
        ticks.append(pts);motion.append(rows);weight.append(scores);lag.append(longer);lag_weight.append(quality)
        log(out,'source_motion_observations',shot=file.stem,frames=len(pts))
    write_packet(detail/'source_motion.npz',pts=np.concatenate(ticks),motion=np.concatenate(motion),weight=np.concatenate(weight),
                 lag4=np.concatenate(lag),weight4=np.concatenate(lag_weight),joint_ids=JOINTS,
                 parameter_sha256=_sha256(path),source_sha256=doc['source']['sha256'])


def support_identity(raw,pts,size,episodes):
    """Assign the separately visible lower shoe on confirmed one-foot poses."""
    raw=raw.copy()
    done=np.zeros(len(pts),bool)
    for a,b,s in episodes:
        ix=np.flatnonzero((pts/12800>=a)&(pts/12800<=b)&~done)
        if not len(ix):continue
        done[ix]=True
        feet=raw[ix,17:23].reshape(len(ix),2,3,3)
        c=feet[:,:,:,:2].mean(2);confidence=feet[:,:,:,2].min(2)
        other=1-s;vertical=c[:,s,1]-c[:,other,1]
        swap=(vertical<-(size[ix]*.15))&(confidence.min(1)>1.8)
        duplicate=(np.linalg.norm(c[:,s]-c[:,other],axis=1)<.075*size[ix])&(confidence.max(1)>2.)
        for pair in [(13,14),(15,16),(17,20),(18,21),(19,22)]:
            ja,jb=pair
            raw[np.ix_(ix[swap],pair)]=raw[np.ix_(ix[swap],[jb,ja])]
        # When the two predictions coincide, one visible shoe has been
        # detected twice. The lower ankle/knee chain identifies which foot.
        # If it is an elevated shoe, its duplicate on the support side is invalid.
        if duplicate.any():
            valid=ix[duplicate];loc=raw[valid,15:17,1].mean(1)
            bottom=raw[valid,11:13,1].mean(1)+.13*size[valid]
            lower=loc>bottom
            for foot,rows in [(other,valid[lower]),(s,valid[~lower])]:
                for k in [13+foot,15+foot,17+3*foot,18+3*foot,19+3*foot]:raw[rows,k,2]=0
    return raw


def independent_pairs(reg,out,path,episodes=(),*,span=2,shot_sources=None):
    """Read landmark-seeded texture. Two-exposure links are reserved for review."""
    if span not in (1,2):raise ValueError('Unsupported native landmark lag')
    ref=json.loads(reg.read_text(encoding='utf8'));steps=[];weights=[];stamps=[];centres=[]
    joints=[13,14,7,8,9,10,15,16];cv2.setNumThreads(2)
    if shot_sources is None:
        shot_sources = [(file, file.with_name(file.name.replace('_limbs','_wide_mask')), 'whole')
                        for file in sorted((out/'subject_review').glob('s??_limbs.npz'))]
    for file, mask, key in shot_sources:
        with np.load(file) as z:
            pts=z['pts'];k=np.nan_to_num(z[key])
            if str(ref['source']['sha256'])!=str(z['source_sha256']):raise ValueError('Wrong source')
        with np.load(mask) as z:
            roi=z['roi'];bits=z['mask_bits'];np.testing.assert_array_equal(pts,z['pts'])
            if str(z['source_sha256'])!=ref['source']['sha256']:raise ValueError('Wrong silhouette source')
        k=support_identity(k,pts,roi[:,2],episodes)
        points=np.concatenate((k[:,joints],k[:,17:19].mean(1)[:,None],k[:,19:20],
                               k[:,20:22].mean(1)[:,None],k[:,22:23]),1)
        diff=np.zeros_like(points[:,:,:2]);weight=np.zeros_like(points[:,:,0]);queue=[]
        for i,(_,im) in enumerate(_official_frames(ref['source']['path'],pts)):
            grey=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(960,540),interpolation=cv2.INTER_AREA)
            if i>=span:
                before=points[i-span];after=points[i]
                dp,w=pixel_step(queue[0],grey,before[:,:2],after[:,:2],roi[i-span],bits[i-span],roi[i],bits[i])
                # Detector displacement independently vetoes background
                # texture and the other foot entering the same image patch.
                tol=np.clip(roi[i,2]*.018,3,13)
                weight[i]=w*((before[:,2]>2.55)&(after[:,2]>2.55))*np.exp(-.5*(np.linalg.norm(before[:,:2]+dp-after[:,:2],axis=1)/tol)**2)
                diff[i]=dp
            queue=(queue+[grey])[-span:]
        stamps.extend(pts);steps.append(diff);weights.append(weight);centres.append(points[:,:,:2])
    name='named_pair_check.npz' if episodes else 'native_pair_check.npz'
    if span==1:name='landmark_step_fit.npz'
    write_packet(path.with_suffix('')/name,pts=stamps,motion=np.concatenate(steps),
                 weight=np.concatenate(weights),uv=np.concatenate(centres),span=span,source_sha256=ref['source']['sha256'])


def background(reg,out,path,intervals):
    doc=json.loads(reg.read_text(encoding='utf8'));sift=cv2.SIFT_create(1800);bf=cv2.BFMatcher()
    cv2.setNumThreads(2);records=[]
    for shot,a,b,reference in intervals:
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:
            pts=z['pts'];roi=z['roi'];bits=z['mask_bits']
        indices=np.flatnonzero((pts/12800>=a)&(pts/12800<=b))
        selected=np.unique(np.r_[indices[::5],indices[-1],np.argmin(abs(pts/12800-reference))])
        features=[]
        for k,(_,img) in zip(selected,_official_frames(doc['source']['path'],pts[selected])):
            sm=cv2.resize(img,(960,540),interpolation=cv2.INTER_AREA);mask=np.full((540,960),255,np.uint8)
            pix=np.unpackbits(bits[k],axis=1);pixels=np.argwhere(pix)
            if len(pixels):
                y,x=pixels.T;lo=np.array([x.min(),y.min()])*roi[k,2]/len(pix)+roi[k,:2]
                hi=np.array([x.max(),y.max()])*roi[k,2]/len(pix)+roi[k,:2]
                cv2.rectangle(mask,tuple(np.floor((lo-12)/2).astype(int)),tuple(np.ceil((hi+12)/2).astype(int)),0,-1)
            mask[:77,:300]=0;mask[458:,814:]=0
            keys,desc=sift.detectAndCompute(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY),mask)
            features.append((2*np.array([v.pt for v in keys]),desc))
        def match(i,j):
            x,d=features[i];y,e=features[j]
            pairs=[m for m,n in bf.knnMatch(d,e,k=2) if m.distance<.76*n.distance]
            if len(pairs)<8:return None
            src=np.array([x[m.queryIdx] for m in pairs]);dst=np.array([y[m.trainIdx] for m in pairs])
            H,ok=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.6)
            if H is None or ok.sum()<8:return None
            use=ok.ravel()!=0
            zoom=np.linalg.norm(H[0,:2])
            if not .22<zoom<4.5 or abs(np.arctan2(H[1,0],H[0,0]))>.15:return None
            if np.linalg.norm(np.ptp(src[use],axis=0))<110 or np.linalg.norm(np.ptp(dst[use],axis=0))<110:return None
            err=np.linalg.norm(src@H[:,:2].T+H[:,2]-dst,axis=1)[use]
            return np.vstack((H,[0,0,1])),int(ok.sum()),float(np.median(err))
        ref=np.argmin(abs(pts[selected]/12800-reference));maps={ref:np.eye(3)}
        for i in np.argsort(abs(np.arange(len(selected))-ref)):
            if i==ref:count,error=0,0.
            else:
                j=ref;result=match(i,j)
                if result is None:
                    j=i+int(np.sign(ref-i));result=match(i,j)
                if result is None:raise ValueError(f'Insufficient fixed scene features at {pts[selected[i]]/12800}')
                H,count,error=result;maps[i]=maps[j]@H
            records.append((int(pts[selected[i]]),int(pts[selected[ref]]),maps[i],count,error))
        log(out,'static_background_measured',shot=shot,frames=len(selected))
    records.sort(key=lambda row:row[0]);pt,ref,transform,count,error=zip(*records)
    write_packet(path.with_suffix('')/'fixed_scene_tracks.npz',pts=pt,reference_pts=ref,transform=transform,
                 inliers=count,median_residual_px=error,source_sha256=doc['source']['sha256'])
