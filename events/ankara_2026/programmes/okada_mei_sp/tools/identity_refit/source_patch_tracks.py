"""Carry original image patches through short gaps using independent source exposures."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import numpy as np
import cv2
from runner_image_review import digest
from visible_motion_pixels import OUT
from joint_review import meta, SourceVideo


def start(xy,guide,conf,pts):
    global X,G,C,PTS,reader
    X,G,C,PTS=xy,guide,conf,pts
    cv2.setNumThreads(1)
    reader=SourceVideo(meta['source']['path'],(1,12800))


def transport(images,ids,step,radius):
    # One bank per age. Patches are seeded on distinct original exposures.
    size=len(ids);k=X.shape[1]
    result=np.zeros((size,radius,k,2),'f4');reliable=np.zeros(result.shape[:-1],'f4')
    args=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,15,.025),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    bank=np.zeros((radius,k,2),'f4');quality=np.zeros((radius,k),'f4')
    pos=np.arange(size) if step>0 else np.arange(size)[::-1]
    for a,b in zip(pos,pos[1:]):
        old,new=ids[a],ids[b]
        bank[0]=X[old];quality[0]=C[old]
        active=np.nonzero(quality>.10)
        if len(active[0]):
            source=bank[active].reshape(-1,1,2)
            guess=source+(G[new,active[1]]-G[old,active[1]])[:,None]
            target,ok,e=cv2.calcOpticalFlowPyrLK(images[a],images[b],source,guess,**args)
            back,rev,_=cv2.calcOpticalFlowPyrLK(images[b],images[a],target,source.copy(),**args)
            cycle=np.linalg.norm(back[:,0]-source[:,0],axis=1)
            in_view=(target[:,0]>=5).all(1)&(target[:,0]<[1915,1075]).all(1)
            yes=ok.ravel().astype(bool)&rev.ravel().astype(bool)&in_view&(cycle<1.6)&(e.ravel()<30)
            quality[active]*=yes*np.exp(-.11*cycle-.005*e.ravel())
            bank[active]=target[:,0]
        result[b]=bank;reliable[b]=quality
        bank[1:]=bank[:-1].copy();quality[1:]=quality[:-1].copy()
    return result,reliable


def sample(task):
    ids,keep=task
    images=[cv2.cvtColor(reader.read(int(PTS[i])),cv2.COLOR_RGB2GRAY) for i in ids]
    samples=[];weights=[]
    for sign in (-1,1):
        a,b=transport(images,ids,sign,7);samples.append(a);weights.append(b)
    samples=np.concatenate(samples,1);weights=np.concatenate(weights,1)
    # Choose the local consensus of patch positions, then use its weighted mean.
    pts=samples.transpose(0,2,1,3);wt=weights.transpose(0,2,1)
    distance=np.linalg.norm(pts[:,:,:,None]-pts[:,:,None],axis=-1)
    quality=np.exp(-.5*(distance/6.)**2)*wt[:,:,None,:]
    votes=quality.sum(-1)
    best=votes.argmax(-1);i,j=np.indices(best.shape);w=quality[i,j,best]
    centre=(w[...,None]*pts).sum(2)/np.maximum(w.sum(2,keepdims=True),1.e-8)
    both=(w[:,:,:7].sum(-1)>.40)&(w[:,:,7:].sum(-1)>.40)
    support=w.sum(2)
    accepted=(support>2.)&(both|((support>3)&(np.linalg.norm(centre-X[ids],axis=-1)<9)))
    return centre[keep],(np.clip(support/4,0,1)*accepted)[keep]


def run(guide_path):
    with np.load(guide_path) as z:
        uv=z['uv'].astype('f4');key=str(z['candidate']);pts=z['pts']
    with np.load(OUT/'limb_tracks.npz') as z:
        xy=z['xy'];q=np.clip((z['confidence']-.8)/2.,0,1)*z['accepted']
    with np.load(OUT/'source_motion.npz') as z:
        shot=z['shot']
    with np.load(OUT/'source_raster.npz') as z:
        obs=z['source'];visible=z['use']
    shoes=uv[:,47:].reshape(len(pts),2,6,2)
    # A leather/metal node seeds a track only where matching original material was read nearby.
    sk=[];quality=[]
    for j in range(6):
        c=int(j>=3)
        dist=np.linalg.norm(shoes[:,:,j,None]-obs[:,:,c],axis=-1)
        dist[~visible[:,:,c]]=1.e5
        i,f=np.indices(dist.shape[:2]);which=dist.argmin(2);delta=dist[i,f,which]
        # Preserve the exterior offset between a material node and the texture patch.
        sk.append(obs[i,f,c,which]);quality.append(np.exp(-.5*(delta/5.)**2))
    s=np.stack(sk,axis=2).reshape(len(pts),12,2);sw=np.stack(quality,2).reshape(len(pts),12)
    guide=uv.copy()
    X=np.concatenate([xy,s],axis=1).astype('f4')
    C=np.concatenate([q,sw],axis=1).astype('f4')
    C*=((X>=5).all(-1)&(X<[1915,1075]).all(-1))
    tasks=[]
    for name in dict.fromkeys(shot.tolist()):
        ii=np.flatnonzero(shot==name)
        for a in range(ii[0],ii[-1]+1,64):
            b=min(a+64,ii[-1]+1);lo=max(ii[0],a-7);hi=min(ii[-1]+1,b+7)
            ids=np.arange(lo,hi);tasks.append((ids,(ids>=a)&(ids<b)))
    with ProcessPoolExecutor(3,initializer=start,initargs=(X,guide,C,pts)) as pool:
        rows=[]
        for i,a in enumerate(pool.map(sample,tasks)):
            rows.append(a)
            if i%25==0:print('source patch tracks',i+1,len(tasks),flush=True)
    xy,w=map(np.concatenate,zip(*rows))
    valid=np.isfinite(xy).all(-1)&np.isfinite(w)
    w=np.where(valid,w,0.)
    xy=np.where(valid[...,None],xy,0.)
    # Convert tracked shoe texture back to the material node via a temporally
    # robust local offset only where the source actually supported that node.
    from scipy.ndimage import median_filter
    offset=np.clip(uv[:,47:]-s,-6,6)
    offset=np.where(sw[...,None]>.2,offset,0)
    xy[:,47:]+=median_filter(offset,(5,1,1))
    np.savez_compressed(OUT/'patch_tracks.npz',xy=xy,weight=w,reference=key,pts=pts,
                        association_sha256=digest(OUT/'limb_tracks.npz'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--guide',type=Path,default=OUT/'second_fit'/'source_readback.npz')
    run(cli.parse_args().guide)
