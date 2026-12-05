"""Associate physical left and right limbs with consecutive source images."""
import json
import cv2
import numpy as np
from .action_clip_input import _official_frames,_sha256
from .programme_pose_evidence import combine
from .programme_seed import read_binding,write_packet,log


def follow(prev,img,points):
    xy=np.nan_to_num(points,nan=-20.).astype('float32').reshape(-1,1,2)*.5
    params=dict(winSize=(23,23),maxLevel=3,criteria=(3,22,.02))
    forward,ok,_=cv2.calcOpticalFlowPyrLK(prev,img,xy,None,**params)
    back,good,_=cv2.calcOpticalFlowPyrLK(img,prev,forward,None,**params)
    diff=np.linalg.norm(back-xy,axis=2).ravel()
    confidence=(ok.ravel()*good.ravel())*np.exp(-.5*(diff/1.25)**2)
    return forward.reshape(-1,2)*2,confidence


def association(points,flow,fb,boxes,prior=None,anchors=None):
    # Input has a pair of fixed limb tuples in each frame. The latent states
    # only name physical sides; all selected coordinates are original image readings.
    n=len(points);q=np.nan_to_num(points)
    pos=np.stack((q,q[:,::-1]),axis=1)
    prediction=np.stack((flow,flow[:,::-1]),axis=1)
    reliable=np.stack((fb,fb[:,::-1]),axis=1)
    size=np.maximum(boxes[:,2:]-boxes[:,:2],1).max(1)
    s=np.stack((np.zeros(n),np.full(n,.022)),axis=1)
    if prior is not None:
        dif=np.linalg.norm(pos[...,:2]-np.nan_to_num(prior[:,None,:,:,:2]),axis=-1)/size[:,None,None,None]
        w=pos[...,2]*np.nan_to_num(prior[:,None,:,:,2])
        s+=.78*(np.minimum(dif,.28)*w).sum((2,3))/w.sum((2,3)).clip(.1)
    if anchors:
        for i,foot,xy in anchors:
            # Named material is close to the foot, distant from the opposite skate when identifiable.
            d=np.linalg.norm(pos[i,:,foot,-1,:2]-xy,axis=-1)/size[i]
            s[i]+=5*np.minimum(d,.9)
    history=[];prev=s[0].copy()
    for i in range(1,n):
        b=pos[i,None,:,:,:,:2];a=pos[i-1,:,None,:,:,:2]
        w=pos[i,None,:,:,:,2]*pos[i-1,:,None,:,:,2]
        support=w.sum((2,3)).clip(.1)
        dist=np.linalg.norm(b-a,axis=-1)/size[i]
        flow_dist=np.linalg.norm(b-prediction[i-1,:,None],axis=-1)/size[i]
        trust=reliable[i-1,:,None]
        residual=np.minimum(dist,.6)*.42+np.minimum(flow_dist,.55)*trust*2
        edge=(residual*w).sum((2,3))/support
        edges=prev[:,None]+edge+.024*(1-np.eye(2))
        select=edges.argmin(0);history.append(select);prev=edges.min(0)+s[i]
    k=int(prev.argmin());route=[k]
    for item in reversed(history):k=int(item[k]);route.append(k)
    return np.array(route[::-1],bool)


def run(reg,out,material,shots=None):
    rec,clock,offsets,names=read_binding(reg)
    samples=json.loads(material.read_text(encoding='utf8'))
    if samples['source_sha256']!=rec['source']['sha256']:
        raise ValueError('Limb identity marks belong to another source')
    allmarks=samples['samples']+samples.get('reviewed_source',{}).get('additional',[])+samples.get('full_fit',[])
    allmarks=[row for row in allmarks if row.get('role')!='check']
    work=out/'subject_review';cv2.setNumThreads(2)
    for name,lo,hi in zip(names,offsets[:-1],offsets[1:]):
        if shots is not None and name not in shots:
            continue
        pixels=work/(name+'_pixels.npz')
        with np.load(pixels if pixels.exists() else out/pixels.name) as z:
            boxes=z['boxes'];pts=z['pts'];raw=z['raw']
            np.testing.assert_array_equal(pts,clock[lo:hi])
        path=work/name/'shoe_evidence'/'wholebody.npz'
        if not path.exists():path=out/name/'shoe_evidence'/'wholebody.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['pts'],pts)
            whole=z['raw']
        turned=work/(name+'_turned.npz')
        if turned.exists():
            with np.load(turned) as z:whole=combine(z['raw'],boxes,whole)
        # Knees, ankles, shoe centre, elbows, wrists and shoulder/hip baselines.
        groups=[([13,15,17,18,19],[14,16,20,21,22]),([7,9],[8,10]),([5,11],[6,12])]
        flat=[j for group in groups for side in group for j in side]
        pts2=whole[:,flat];flow=np.nan_to_num(pts2[...,:2]).copy();fb=np.zeros(pts2.shape[:2])
        prev=None
        for i,(_,im) in enumerate(_official_frames(rec['source']['path'],pts)):
            gray=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            if prev is not None: flow[i-1],fb[i-1]=follow(prev,gray,pts2[i-1,:,:2])
            prev=gray
        masks=[];pos=0
        for num,(left,right) in enumerate(groups):
            k=len(left);order=np.array([left,right]);values=whole[:,order]
            pred=flow[:,pos:pos+2*k].reshape(-1,2,k,2)
            valid=fb[:,pos:pos+2*k].reshape(-1,2,k)
            marks=[(np.searchsorted(pts,row['pts']),['left','right'].index(row['foot']),np.asarray(row['segment']).mean(0))
                   for row in allmarks if row['shot']==name] if num==0 else []
            swapped=association(values,pred,valid,boxes,anchors=marks);masks.append(swapped)
            whole[np.ix_(swapped,left)],whole[np.ix_(swapped,right)]=whole[np.ix_(swapped,right)].copy(),whole[np.ix_(swapped,left)].copy()
            if num==1:
                l=np.arange(91,112);r=np.arange(112,133)
                whole[np.ix_(swapped,l)],whole[np.ix_(swapped,r)]=whole[np.ix_(swapped,r)].copy(),whole[np.ix_(swapped,l)].copy()
            # The body detector can swap identities independently of the whole-body detector.
            l=[j for j in left if j<17];r=[j for j in right if j<17]
            q=raw[:,np.array([l,r])];kp=len(l);reference=whole[:,np.array([l,r])]
            prior_flow=np.nan_to_num(q[...,:2]);trust=np.zeros(q.shape[:3])
            change=association(q,prior_flow,trust,boxes,prior=reference)
            raw[np.ix_(change,l)],raw[np.ix_(change,r)]=raw[np.ix_(change,r)].copy(),raw[np.ix_(change,l)].copy()
            pos+=2*k
        write_packet(work/(name+'_limbs.npz'),pts=pts,whole=whole,raw=raw,flip=np.stack(masks,1),
                     source_sha256=rec['source']['sha256'],material_sha256=_sha256(material))
        log(out,'source_limb_identity',shot=name,frames=len(pts),foot_swap_frames=int(masks[0].sum()))
