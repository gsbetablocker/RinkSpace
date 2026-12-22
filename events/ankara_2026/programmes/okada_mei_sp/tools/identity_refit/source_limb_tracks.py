"""Follow anatomical chains through short detector swaps and misplaced detections."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from visible_motion_pixels import OUT
from runner_image_review import WORK


def associate(raw, orig, transport, votes, shot, left, right, lower):
    n=len(raw)
    ids=np.stack([left,right])
    pair=np.asarray(raw[:,ids,:2])
    anchors=orig[:,ids]
    velocity=transport[:,ids]
    covered=votes[:,ids]>=3
    first=pair[:-1];second=pair[1:]
    def difference(delta):
        return np.minimum(np.linalg.norm(delta,axis=-1),120.)
    conf=np.clip(raw[:,ids,2]/3.,.15,1.)
    cost=[]
    for swapped in (False,True):
        end=second[:,::-1] if swapped else second
        quality=np.minimum(conf[:-1],conf[1:,::-1] if swapped else conf[1:])
        residual=end-first-velocity*np.where(covered,1.,0.)[...,None]
        cost.append((difference(residual)*quality).mean((1,2)))
    nominal,exchange=cost
    # Persistent identity evidence comes from body side labels and the rigid leg chain.
    # A single bad midpoint is capped, so it cannot dictate the direction of a run.
    observation=[(difference(pts-anchors)*conf).mean((1,2)) for pts in (pair,pair[:,::-1])]
    prior=np.stack(observation,1)*(.24 if lower else .035)
    prior[:,1]+=(3.5 if lower else 2.8)
    route=np.zeros((n,2),int);result=np.zeros(n,int)
    starts=np.r_[0,np.flatnonzero(shot[:-1]!=shot[1:])+1,n]
    for lo,hi in zip(starts,starts[1:]):
        score=prior[lo].copy()
        for i in range(lo+1,hi):
            keep=score+nominal[i-1]
            flip=score[::-1]+exchange[i-1]+3.
            stay=keep<=flip
            route[i]=np.where(stay,[0,1],[1,0])
            score=prior[i]+np.minimum(keep,flip)
        result[hi-1]=score.argmin()
        for i in range(hi-1,lo,-1):result[i-1]=route[i,result[i]]
    return result.astype(bool)


def clean(xy,confidence,flow,votes,shot,scale):
    # Competing interpolation across a short run must agree with the motion on
    # both sides. A real fast sweep then keeps its endpoints and speed.
    n,k=confidence.shape;accepted=np.isfinite(xy).all(-1)&(confidence>.65)
    result=xy.copy()
    starts=np.r_[0,np.flatnonzero(shot[:-1]!=shot[1:])+1,n]
    for lo,hi in zip(starts,starts[1:]):
        pts=xy[lo:hi];m=len(pts);a=accepted[lo:hi];band=scale[lo:hi,None]
        # Compare the centre to interpolation between robust flanking positions.
        # Endpoints are medians of three velocity-compensated observations.
        for radius in (6,4,3):
            ix=np.arange(m)
            def side(sign):
                distance=np.arange(radius,radius+3)
                i=np.clip(ix[:,None]+sign*distance,0,m-1)
                nodes=pts[i]
                motion=np.median(np.diff(nodes,axis=1),axis=1)
                return np.median(nodes-motion[:,None]*np.arange(-1,2)[None,:,None,None],axis=1),motion*sign
            before,v0=side(-1);after,v1=side(1)
            middle=(before+after)*.5
            dev=np.linalg.norm(pts-middle,axis=-1)
            span=radius+1.
            # Large excursions are allowed when the adjacent velocities describe
            # the turn. Reject jumps which leave and rejoin the same visual path.
            margin=.22*np.linalg.norm(after-before,axis=-1)+.55*span*np.linalg.norm(v1-v0,axis=-1)
            bad=(dev>band*(1.5 if radius==6 else 1.15)+margin)
            axis=after-before
            axis/=np.maximum(np.linalg.norm(axis,axis=-1,keepdims=True),1.)
            normal=axis[...,::-1]*[-1.,1.]
            off_path=np.abs(((pts-middle)*normal).sum(-1))
            allowance=band*1.4+.48*span*np.abs(((v1-v0)*normal).sum(-1))
            bad|=off_path>allowance
            bad[:radius+2]=False;bad[-radius-2:]=False
            a&=~bad
        for j in range(k):
            keep=np.flatnonzero(a[:,j])
            if len(keep)<2:continue
            missing=np.flatnonzero(~a[:,j])
            if not len(missing):continue
            at=np.searchsorted(keep,missing)
            s=keep[(at-1).clip(0,len(keep)-1)];e=keep[at.clip(0,len(keep)-1)]
            choose=(e>s)&(e-s<=24)
            y=PchipInterpolator(keep,pts[keep,j],axis=0,extrapolate=False)(missing[choose])
            result[lo+missing[choose],j]=y
    return result,accepted


def build():
    with np.load(OUT/'source_motion.npz') as z:
        obs=z['observations'];uv=z['uv'];fl=z['flow'][:,:,0];votes=z['votes'][:,:,0];shot=z['shot'];pts=z['pts']
    with np.load(WORK/'visible_programme'/'wholebody133.npz') as z:raw=z['raw']
    n=len(obs);order=np.broadcast_to(np.arange(47),(n,47)).copy()
    swaps=[]
    for left,right,extra in [([5,7,9],[6,8,10],True),([11,13,15],[12,14,16],False)]:
        swap=associate(obs,uv,fl,votes,shot,left,right,not extra);swaps.append(swap)
        if extra:left=left+list(range(17,32));right=right+list(range(32,47))
        order[np.ix_(swap,left+right)]=np.array(right+left)
    ii=np.arange(n)[:,None]
    reassigned=obs[ii,order];source_flow=fl[ii[:-1],order[:-1]];usable=votes[ii[:-1],order[:-1]]
    scale=np.clip(np.linalg.norm(uv[:,[5,6]].mean(1)-uv[:,[11,12]].mean(1),axis=-1)*.115,9,34)
    xy,accepted=clean(reassigned[:,:,:2],reassigned[:,:,2],source_flow,usable,shot,scale)
    # The separate hand head resolves a wrist which has fallen onto a skirt.
    for f in (0,1):
        j=9+f;hands=raw[np.arange(n),np.where(swaps[0],112-21*f,91+21*f),:2]
        closed=np.linalg.norm(hands-xy[:,j],axis=-1)<.65*scale
        xy[:,j]=np.where((~accepted[:,j]&closed)[:,None],.75*hands+.25*xy[:,j],xy[:,j])
    # Move finger targets with their wrist when the detector has followed a
    # completely different body part. Finger articulation stays independent.
    for f in (0,1):
        j=9+f;finger=slice(17+15*f,32+15*f);off=xy[:,j]-reassigned[:,j,:2]
        bad=(~accepted[:,j])&(np.linalg.norm(off,axis=-1)>scale)
        finger_centre=np.mean(xy[:,finger],axis=1)
        duplicate=bad&(np.linalg.norm(finger_centre-reassigned[:,j,:2],axis=-1)<np.linalg.norm(finger_centre-xy[:,j],axis=-1))
        xy[duplicate,finger]+=off[duplicate,None]
    feet=raw[:,17:23].reshape(n,2,3,3).copy()
    feet[swaps[1]]=feet[swaps[1],::-1]
    shoe_xy=feet[:,:,:,:2].reshape(n,6,2)
    toes,shoe_ok=clean(shoe_xy,feet[:,:,:,2].reshape(n,6),None,None,shot,scale)
    np.savez_compressed(OUT/'limb_tracks.npz',pts=pts,xy=xy,accepted=accepted,confidence=reassigned[:,:,2],
        flow=source_flow,votes=usable,order=order,shoe_xy=toes.reshape(n,2,3,2),shoe_ok=shoe_ok.reshape(n,2,3),
        shoe_conf=feet[:,:,:,2],arm_swapped=swaps[0],leg_swapped=swaps[1])
    print('side corrections',*[int(v.sum()) for v in swaps],flush=True)


if __name__=='__main__':build()
