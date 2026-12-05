"""Measure boot material on native spin exposures from local RGB masks."""
import json

import cv2
import numpy as np

from .action_clip_input import _official_frames, _sha256
from .programme_seed import log, read_binding, write_packet
from .programme_source_mask import image_model


def collect(reg, out, path, holds, pose, tracks, weights, destination, *, whole_programme=False):
    import torch

    record, pts, starts, shots = read_binding(reg)
    source = record['source']['sha256']
    notes = json.loads(holds.read_text(encoding='utf8'))
    if notes['source_sha256'] != source:
        raise ValueError('Spin holds are from another film')
    with np.load(pose) as z, np.load(tracks) as tr, np.load(path) as body:
        for layer in (z,tr,body):
            np.testing.assert_array_equal(pts,layer['pts'])
            if str(layer['source_sha256']) != source:
                raise ValueError('Different boot source clock or image')
        obs = z['whole']
        tracked, quality = tr['uv'],tr['quality']
        from .programme_subject_evidence import load
        identity=load(body,out,pts,np.repeat(shots,np.diff(starts))) if whole_programme else None
    if identity is not None:
        obs[identity['ids']]=identity['whole']
    frames = np.full(len(pts),whole_programme,bool)
    t = pts/12800.
    for event in notes['spin_holds']:
        a,b = event['range']
        frames |= (t>=a-.12)&(t<=b+.12)
    centre = np.zeros((len(pts),2,2))
    confidence = np.zeros((len(pts),2))
    bounds = np.zeros((len(pts),2,3))
    bits = np.zeros((len(pts),2,64,8),np.uint8)
    side = 256
    model,mean,std,model_hash = image_model(weights,side)
    cv2.setNumThreads(1)
    for shot,lo,hi in zip(shots,starts[:-1],starts[1:]):
        ids = np.flatnonzero(frames[lo:hi])+lo
        if not len(ids):
            continue
        with np.load(path.with_suffix('')/(shot+'.npz')) as z, np.load(out/'subject_review'/(shot+'_mask.npz')) as matte:
            np.testing.assert_array_equal(pts[lo:hi],z['pts'])
            np.testing.assert_array_equal(pts[lo:hi],matte['pts'])
            nodes = z['skate6_uv'][:,:,:3]
            matte_bits,matte_roi = matte['mask_bits'],matte['roi']
        masks={}
        if identity is not None:
            masks={i-lo:(bits,roi) for i,bits,roi in zip(identity['mask_ids'],identity['mask_bits'],identity['roi'])
                   if lo<=i<hi}
        samples = []
        def process():
            rgb = torch.from_numpy(np.stack([s[0] for s in samples])).cuda().permute(0,3,1,2).float()/255
            boxes = torch.as_tensor(np.stack([s[1] for s in samples]),device='cuda',dtype=torch.float32)[:,None]
            with torch.inference_mode():
                pred = model(pixel_values=((rgb-mean)/std).bfloat16(),input_boxes=boxes,multimask_output=True)
            masks = pred.pred_masks[:,0].float().cpu().numpy()>0
            scores = pred.iou_scores[:,0].float().cpu().numpy()
            for s,binary,qs in zip(samples,masks,scores):
                image,_,i,f,xy,size,length,fg = s
                for mask,score in zip(binary,qs):
                    yy,xx=np.nonzero(mask)
                    if len(xx)<14 or min(xx.min(),yy.min())<1 or max(yy.max(),xx.max())>=63:
                        continue
                    span=np.array([np.ptp(xx)+1,np.ptp(yy)+1])*size/64
                    ratio=max(span)/length
                    if not .35<ratio<1.75 or min(span)<.12*length:
                        continue
                    tiny=cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA)
                    pixels=tiny[yy,xx].astype(float)
                    chroma=pixels.max(1)-pixels.min(1)
                    neutral=((chroma<32)&(pixels.mean(1)>97)).mean()
                    foreground=fg[yy,xx].mean()
                    fill=len(xx)/np.prod(span*64/size)
                    if neutral<.38 or fill<.26:
                        continue
                    # A box is only a search region. Its location never enters
                    # the recorded material centroid, which is measured on RGB.
                    confidence0=score*np.sqrt(neutral)*(.35+.65*foreground)*min(1,fill/.46)
                    confidence0*=np.exp(-.5*(np.log(ratio)/.72)**2)
                    if confidence0<=confidence[i,f]:
                        continue
                    confidence[i,f]=confidence0
                    centre[i,f]=xy+(np.array([xx.mean(),yy.mean()])+.5)*size/64-.5
                    bounds[i,f]=[*xy,size]
                    bits[i,f]=np.packbits(mask,axis=1)
            samples.clear()
        for i,(stamp,im) in zip(ids,_official_frames(record['source']['path'],pts[ids]),strict=True):
            if stamp!=pts[i]:
                raise ValueError('Wrong footwear RGB exposure')
            j=i-lo
            bits0,roi0=masks.get(j,(matte_bits[j],matte_roi[j]))
            actor=np.unpackbits(bits0,axis=1)
            mx,my,ms=roi0
            for f in (0,1):
                shoe=nodes[j,f]
                old=shoe.mean(0)
                ankle=obs[i,15+f,:2]
                foot=obs[i,17+3*f:20+3*f,:2]
                anchor=.23*ankle+.49*foot[:2].mean(0)+.28*foot[2]
                body_extent=max(80.,np.ptp(obs[i,:17,0]),np.ptp(obs[i,:17,1]))
                length=np.clip(max(.095*body_extent,np.max(np.linalg.norm(shoe[:,None]-shoe[None],axis=2))),23,154)
                prompts=[old,anchor]
                if quality[i,f]>.18:
                    prompts.append(tracked[i,f])
                used=[]
                for point in prompts:
                    if not np.isfinite(point).all() or any(np.linalg.norm(point-u)<.30*length for u in used):
                        continue
                    if np.any(point<-length*.5) or np.any(point>np.asarray(im.shape[1::-1])+length*.5):
                        continue
                    used.append(point)
                    size=3.5*length
                    xy=point-size/2
                    tr=np.array([[side/size,0,-xy[0]*side/size],[0,side/size,-xy[1]*side/size]])
                    crop=cv2.warpAffine(im,tr,(side,side),flags=cv2.INTER_LINEAR)[:,:,::-1].copy()
                    box=np.array([.28,.28,.72,.72])*side
                    height,width=actor.shape
                    coords=(xy[None,:]+(np.arange(64)[:,None]+.5)*size/64-[mx,my])*[width,height]/ms
                    gx,gy=np.floor(coords).astype(int).T
                    inside=(gx[None]>=0)&(gx[None]<width)&(gy[:,None]>=0)&(gy[:,None]<height)
                    fg=inside & (actor[gy.clip(0,height-1)[:,None],gx.clip(0,width-1)]>0)
                    samples.append((crop,box,i,f,xy,size,length,fg))
                    if len(samples)>=12:
                        process()
        if samples:
            process()
        log(out,'native_boot_masks',shot=shot,accepted=int((confidence[ids]>.42).sum()),exposures=len(ids))
    write_packet(destination,pts=pts,uv=centre,quality=confidence,roi=bounds,mask_bits=bits,
                 source_sha256=source,model_sha256=model_hash,search_parent_sha256=_sha256(path),
                 holds_sha256=_sha256(holds),pose_sha256=_sha256(pose),texture_sha256=_sha256(tracks),
                 whole_programme=whole_programme)
    return destination
