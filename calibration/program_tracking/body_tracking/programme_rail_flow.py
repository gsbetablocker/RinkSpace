"""Carry named visible steel segments only while source texture agrees in both directions."""
import json
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_seed import read_binding,write_packet


def run(reg,out,path,destination=None):
    rec,clock,offsets,names=read_binding(reg);m=json.loads(path.read_text(encoding='utf8'))
    promoted={(row['pts'],row['foot']) for row in m.get('reviewed_source',{}).get('promote_to_fit',[])}
    rows=m['samples']+m.get('reviewed_source',{}).get('additional',[])+m.get('full_fit',[])
    rows=[r for r in rows if r.get('role')!='check' or (r['pts'],r['foot']) in promoted]
    n=len(clock);curves=np.zeros((n,2,5,2));quality=np.zeros((n,2))
    cv2.setNumThreads(1)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        for row in [r for r in rows if r['shot']==name]:
            i=np.searchsorted(clock,row['pts']);f=['left','right'].index(row['foot'])
            line=np.asarray(row['segment'],dtype=np.float32);samples=np.linspace(line[0],line[-1],5)
            curves[i,f]=samples;quality[i,f]=1.
            left=max(lo,i-10);right=min(hi,i+11)
            images=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for _,im in _official_frames(rec['source']['path'],clock[left:right])]
            center=i-left
            for sign in (-1,1):
                pts=samples.copy()
                for j in range(center+sign,-1 if sign<0 else len(images),sign):
                    before,after=images[j-sign],images[j]
                    mask=np.zeros(before.shape,np.uint8)
                    cv2.line(mask,tuple(np.rint(pts[0]).astype(int)),tuple(np.rint(pts[-1]).astype(int)),255,18)
                    corners=cv2.goodFeaturesToTrack(before,40,.008,3,mask=mask)
                    if corners is None or len(corners)<4:break
                    opts=dict(winSize=(21,21),maxLevel=3,criteria=(3,24,.025))
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(before,after,corners,None,**opts)
                    back,check,_=cv2.calcOpticalFlowPyrLK(after,before,nxt,None,**opts)
                    valid=(ok[:,0]>0)&(check[:,0]>0)&(np.linalg.norm(back-corners,axis=2)[:,0]<.95)
                    if valid.sum()<4:break
                    A,inlier=cv2.estimateAffinePartial2D(corners[valid],nxt[valid],method=cv2.RANSAC,ransacReprojThreshold=1.3)
                    if A is None or inlier.sum()<4 or inlier.mean()<.55:break
                    scale=np.linalg.norm(A[0,:2])
                    if not .81<scale<1.2:break
                    pts=cv2.transform(pts[None],A)[0]
                    if (pts[:,0]<1).any() or (pts[:,0]>1918).any() or (pts[:,1]<1).any() or (pts[:,1]>1078).any():break
                    weight=float(inlier.mean())*.78*np.exp(-abs(j-center)/9.)
                    if weight>quality[left+j,f]:
                        quality[left+j,f]=weight;curves[left+j,f]=pts
    write_packet(destination or out/'subject_review'/'named_steel_flow.npz',pts=clock,curve=curves,quality=quality,
                 source_sha256=rec['source']['sha256'],material_sha256=_sha256(path))
    print('traced source steel observations',np.count_nonzero(quality))


def free_boots(reg,out,events,destination=None):
    """Track the visible lifted boot from source reads, with independent checks withheld."""
    rec,clock,offsets,names=read_binding(reg);m=json.loads(events.read_text(encoding='utf8'))
    if m['source_sha256']!=rec['source']['sha256']:raise ValueError('Wrong source for free-boot observations')
    coords=np.zeros((len(clock),2,2));weight=np.zeros((len(clock),2));radius=np.zeros_like(weight)
    rows=m['free_boot_pixels']['rows'];cv2.setNumThreads(1)
    for row in rows:
        if row['role']!='fit':continue
        shot=list(names).index(row['shot']);i=int(np.searchsorted(clock,row['pts']));foot=['left','right'].index(row['foot'])
        if clock[i]!=row['pts']:raise ValueError('Unknown source timestamp')
        low=max(offsets[shot],i-9);high=min(offsets[shot+1],i+10)
        ims=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for _,im in _official_frames(rec['source']['path'],clock[low:high])]
        seed=np.asarray(row['boot_centre_uv'],np.float32);rad=row['radius_px']
        coords[i,foot]=seed;radius[i,foot]=rad;weight[i,foot]=1.
        for sign in [-1,1]:
            xy=seed.copy()
            for next_idx in range(i+sign,low-1 if sign<0 else high,sign):
                prev=ims[next_idx-sign-low];cur=ims[next_idx-low];mask=np.zeros_like(prev)
                cv2.circle(mask,tuple(np.rint(xy).astype(int)),int(np.clip(rad*1.7,9,34)),255,-1)
                pts=cv2.goodFeaturesToTrack(prev,30,.008,3,mask=mask)
                if pts is None or len(pts)<4:break
                opts=dict(winSize=(23,23),maxLevel=3,criteria=(3,25,.025))
                nxt,ok,_=cv2.calcOpticalFlowPyrLK(prev,cur,pts,None,**opts)
                ret,back,_=cv2.calcOpticalFlowPyrLK(cur,prev,nxt,None,**opts)
                good=(ok[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(pts-ret,axis=2)[:,0]<1.)
                if good.sum()<4:break
                a,inside=cv2.estimateAffinePartial2D(pts[good],nxt[good],method=cv2.RANSAC,ransacReprojThreshold=1.65)
                if a is None or inside.sum()<4 or inside.mean()<.60 or not .76<np.linalg.norm(a[0,:2])<1.29:break
                xy=a[:,:2]@xy+a[:,2]
                if np.any(xy<1) or np.any(xy>[1918,1078]):break
                conf=.85*inside.mean()*np.exp(-abs(next_idx-i)/8.)
                if conf>weight[next_idx,foot]:
                    coords[next_idx,foot]=xy;radius[next_idx,foot]=rad+abs(next_idx-i)*.5;weight[next_idx,foot]=conf
    for row in rows:
        if row['role']=='check':
            i=np.searchsorted(clock,row['pts']);weight[i,['left','right'].index(row['foot'])]=0
    write_packet(destination or out/'subject_review'/'free_boot_flow.npz',pts=clock,uv=coords,quality=weight,radius=radius,
                 source_sha256=rec['source']['sha256'],evidence_sha256=_sha256(events))
    print('source free boot observations',np.count_nonzero(weight))
