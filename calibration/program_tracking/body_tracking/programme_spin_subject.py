"""Recover a filmed spin where the actor and an elevated rinkside person overlap in projection."""
import json
import sys

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.special import expit

from .action_clip_input import _official_frames, _sha256
from .programme_pose_evidence import combine
from .programme_seed import write_packet
from .programme_source_mask import image_model


def remeasure(reg,out,pixels,prior,dest,mask_model,pose_model,runtime,shot,interval,support_foot):
    """Use on a source-reviewed single-foot spin with the actor on the ice below the official."""
    import torch
    rec=json.loads(reg.read_text(encoding='utf8'))
    sha=rec['source']['sha256']
    stance=('left','right').index(support_foot)
    dest.mkdir(parents=True,exist_ok=True)
    old=out/'subject_review'/(shot+'_mask.npz')
    source=rec['source']['path']
    with np.load(old) as f: orig=dict(f)
    with np.load(prior) as f: prop=dict(f)
    with np.load(pixels) as f: det=dict(f)
    for z in [orig,prop,det]:
        if str(z['source_sha256'])!=sha:raise ValueError('Different source film for detector and matte')
        np.testing.assert_array_equal(z['pts'],orig['pts'])
    pts=orig['pts'];sec=pts/12800.;ids=np.flatnonzero((sec>=interval[0])&(sec<=interval[1]))
    tb=prop['matte_boxes'];db=det['boxes'];inter=(np.minimum(tb[:,2:],db[:,2:])-np.maximum(tb[:,:2],db[:,:2])).clip(0).prod(1)
    conflict=(inter/np.minimum((tb[:,2:]-tb[:,:2]).prod(1),(db[:,2:]-db[:,:2]).prod(1)).clip(1)<.20)
    conflict&=np.isin(np.arange(len(pts)),ids)
    # During this filmed supported spin, the athlete's blade stays below the boards.
    # Each disjoint pair contains the small elevated judge and the full-height athlete.
    bad=conflict & (db[:,3]<tb[:,3]);bad_prior=conflict & ~bad
    if np.any(abs(db[conflict,3]-tb[conflict,3])<=.24*rec['source'].get('height',1080)):
        raise ValueError('Source identity is ambiguous in the selected interval')
    tb=tb.astype(float);tb[bad_prior]=db[bad_prior]
    near_floor=median_filter(tb[:,3],size=15)
    truncated=(~conflict)&(tb[:,3]<near_floor-.16*(near_floor-tb[:,1]))&(db[:,3]>near_floor-.07*(near_floor-db[:,1]))
    truncated&=np.isin(np.arange(len(pts)),ids)
    tb[truncated]=db[truncated]
    side=512
    model,mean,std,modelhash=image_model(mask_model,side)
    sys.path[:0]=[str(runtime/'exmr_packages'),str(runtime/'ExMR')]
    import onnxruntime as ort
    from exmr.preprocessing.keypoints import rtmw
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.log_severity_level=3
    sess=ort.InferenceSession(str(pose_model),sess_options=opt,providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    if sess.get_providers()[0]!='CUDAExecutionProvider':raise RuntimeError('CUDA provider unavailable for rotated pose views')
    angles=[0,90,-90,180,45,-45]
    views=[];boxes=[];masks=[];quality=[];rois=[]
    near_top=median_filter(tb[:,1],size=7);near_bottom=median_filter(tb[:,3],size=13)
    for i,(stamp,bgr) in zip(ids,_official_frames(source,pts[ids]),strict=True):
        if stamp!=pts[i]:raise ValueError('Different native exposure')
        b=tb[i].astype(float).copy();b[1]=min(b[1],near_top[i]);b[3]=max(b[3],near_bottom[i])
        size=max(b[2]-b[0],b[3]-b[1],190)*1.72
        xy=(b[:2]+b[2:]-size)/2;fac=side/size
        A=np.array([[fac,0,-xy[0]*fac],[0,fac,-xy[1]*fac]])
        img=cv2.warpAffine(bgr,A,(side,side))
        base=orig if bad_prior[i] or truncated[i] else prop
        a=base['roi'][i];oldbits=np.unpackbits(base['mask_bits'][i],axis=1)
        B=np.array([[a[2]*fac/len(oldbits),0,(a[0]-xy[0])*fac],[0,a[2]*fac/len(oldbits),(a[1]-xy[1])*fac]])
        prior512=cv2.warpAffine(oldbits,B,(side,side),flags=cv2.INTER_NEAREST)
        if bad_prior[i] or truncated[i]:
            bounds=np.rint((db[i]-np.tile(xy,2))*fac).astype(int)
            xx,yy,XX,YY=bounds
            prior512[:max(0,yy-5)]=0;prior512[min(side,YY+8):]=0
            prior512[:,:max(0,xx-16)]=0;prior512[:,min(side,XX+16):]=0
            cc,lab,stats,_=cv2.connectedComponentsWithStats(prior512)
            if cc>1:prior512=(lab==1+stats[1:,4].argmax()).astype('uint8')
            else:
                # Use source detector body landmarks when its independent silhouette is empty.
                raw=det['raw'][i]
                coords=np.rint((raw[:,:2]-xy)*fac).astype(int)
                for k,j in [(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
                    if min(raw[k,2],raw[j,2])>.22:cv2.line(prior512,tuple(coords[k]),tuple(coords[j]),1,12)
        dist=cv2.distanceTransform(prior512,cv2.DIST_L2,3);ys,xs=np.nonzero(prior512)
        prompts=[]
        for lo,hi in [(0,.48),(.48,.78),(.78,1.0)]:
            region=dist.copy();region[:int(ys.min()+lo*np.ptp(ys))]=0;region[int(ys.min()+hi*np.ptp(ys))+1:]=0
            y,x=np.unravel_index(np.argmax(region),region.shape);prompts.append([x,y])
        # The judge is visually distinct above the head/shoulders, including when their boxes overlap.
        prompts.append([np.median(xs),max(1,ys.min()-.10*side)])
        box=(b-np.tile(xy,2))*fac+[-.09*side,-.025*side,.09*side,.035*side]
        with torch.inference_mode():
            image=torch.from_numpy(img[:,:,::-1].copy()).cuda().permute(2,0,1)[None].float()/255
            res=model(pixel_values=((image-mean)/std).bfloat16(),
                      input_boxes=torch.tensor(box,device='cuda',dtype=torch.float32)[None,None],
                      input_points=torch.tensor(prompts,device='cuda',dtype=torch.float32)[None,None],
                      input_labels=torch.tensor([1,1,1,0],device='cuda')[None,None],multimask_output=True)
        candidates=res.pred_masks[0,0].float().cpu().numpy()>0
        q=res.iou_scores[0,0].float().cpu().numpy();prior128=cv2.resize(prior512,(128,128),interpolation=cv2.INTER_NEAREST)>0
        scores=[];chosen=[]
        for k,mask in enumerate(candidates):
            _,lab,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
            if lab.max():
                hits=np.bincount(lab[prior128],minlength=len(stats));hits[0]=0
                main=lab==hits.argmax() if hits[1:].any() else np.zeros_like(mask)
            else:main=mask
            overlap=(prior128&main).sum()/max(1,(prior128|main).sum())
            scores.append(.65*overlap+.35*q[k]);chosen.append(main)
        pick=int(np.argmax(scores));mask=chosen[pick]
        if mask.sum()<60 or max(scores)<.44:mask=prior128
        masks.append(np.packbits(mask,axis=-1));quality.append(scores[pick]);rois.append([*xy,size])
        # Use the RGB image with a softly attenuated background for the rotated passes.
        matte=cv2.resize(mask.astype('uint8'),(side,side),interpolation=cv2.INTER_NEAREST)
        halo=cv2.GaussianBlur(cv2.dilate(matte,np.ones((19,19),np.uint8)).astype('float32'),(0,0),5)
        clean=np.uint8(img*(.61+.39*halo[:,:,None])+49*(1-halo[:,:,None]))
        yy,xx=np.nonzero(matte);low=np.array([xx.min(),yy.min()]);high=np.array([xx.max(),yy.max()])
        box=np.r_[xy+low/fac,xy+high/fac];boxes.append(box)
        center=(low+high)*.5;sz=np.maximum(high-low,[.62*(high[1]-low[1]),16]);batch=[];aff=[]
        for deg in angles:
            c,s=abs(np.cos(np.radians(deg))),abs(np.sin(np.radians(deg)))
            width=max(c*sz[0]+s*sz[1],.75*(s*sz[0]+c*sz[1]))*1.25
            M=cv2.getRotationMatrix2D(tuple(center),deg,288/width);M[:,2]+=[144-center[0],192-center[1]]
            patch=cv2.warpAffine(clean,M,(288,384))
            batch.append(np.ascontiguousarray(((patch-rtmw.MEAN)/rtmw.STD).transpose(2,0,1),dtype=np.float32))
            aff.append(M)
        sx,sy=sess.run(None,{sess.get_inputs()[0].name:np.stack(batch)})
        coord,score=rtmw._get_simcc_maximum(sx,sy)
        uv=np.stack([xy+cv2.transform(c[None].astype('f')*.5,cv2.invertAffineTransform(M))[0]/fac for c,M in zip(coord,aff)])
        views.append(np.concatenate([uv,score[:,:,None]],axis=2))
    views=np.asarray(views,dtype=np.float32);boxes=np.asarray(boxes);norm=views.copy()
    norm[:,:,:,2]=expit((norm[:,:,:,2]-4.2)/1.05)
    whole=combine(norm[:,1:],boxes,norm[:,0])
    lower=np.array([[13,15,17,18,19],[14,16,20,21,22]])
    for i,row in enumerate(norm):
        for physical in range(2):
            foot=(row[:,16,1]>row[:,15,1]).astype(int)
            if physical!=stance:foot=1-foot
            select=row[np.arange(len(row))[:,None],lower[foot]]
            wt=select[:,:,2]*(np.abs(row[:,15,1]-row[:,16,1])[:,None]>.17*(boxes[i,3]-boxes[i,1]))
            wc=wt.copy()
            for _ in range(4):
                center=(wc[:,:,None]*select[:,:,:2]).sum(0)/wc.sum(0).clip(.001)[:,None]
                wc=wt/np.maximum(1,np.linalg.norm(select[:,:,:2]-center,axis=2)/10)**2
            whole[i,lower[physical],:2]=center
            whole[i,lower[physical],2]=np.clip(wc.sum(0)/3,0,.99)
    ob=dest/(shot+'_corrected.npz')
    write_packet(ob,pts=pts[ids],boxes=boxes,whole=whole,raw=whole[:,:17],views=views,mask_bits=masks,roi=rois,
                 quality=quality,wrong_detector=bad[ids],wrong_prior=bad_prior[ids],partial_prior=truncated[ids],source_sha256=sha,model_sha256=modelhash,pose_sha256=_sha256(pose_model))
    doc=dict(shot=shot,source_sha256=sha,observations=ob.name,observations_sha256=_sha256(ob),
             original_mask_sha256=_sha256(old),independent_mask_sha256=_sha256(prior),original_detections_sha256=_sha256(pixels),
             frames=len(ids),wrong_detector_pts=pts[bad].astype(int).tolist(),wrong_prior_pts=pts[bad_prior].astype(int).tolist(),partial_prior_pts=pts[truncated].astype(int).tolist(),source_s=[sec[ids[0]],sec[ids[-1]]])
    (dest/'manifest.json').write_text(json.dumps(doc,indent=2),encoding='utf8')
    return dest/'manifest.json'
