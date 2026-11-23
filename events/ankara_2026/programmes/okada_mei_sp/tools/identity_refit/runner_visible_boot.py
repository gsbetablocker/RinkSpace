"""Recover a visible shoe silhouette inside native source foot crops, including end-on views."""
import sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from runner_image_review import ROOT,WORK,OBS,read_json,digest
from rinkspace.viewer3d.source import SourceVideo

def inputs():
    with np.load(OBS/'body_track_source.npz') as z:
        ix=z['model_joint_ids'].argsort(1);uv=np.take_along_axis(z['uv'],ix[:,:,None],axis=1);pts=z['pts']
    with np.load(WORK/'named_delivery_whole.npz') as z:swap=z['source_leg_identity'][:,1]>.5
    for k in (13,15):uv[swap,k:k+2]=uv[swap,k:k+2][:,::-1]
    with np.load(OBS/'shoe_occlusion_source.npz') as sh:
        region=np.where(sh['boundary_valid'][...,None],sh['region'],np.nan);visible=sh['visible']&(sh['role']==1)
    return pts,uv,region,visible

def prompts(body,outline,visible):
    result=[]
    for f in range(2):
        ank,knee=body[15+f],body[13+f];v=ank-knee
        if not np.isfinite([ank,knee]).all():result.append(None);continue
        leg=np.linalg.norm(v);unit=v/max(1.,leg)
        pt=ank+unit*np.clip(.23*leg,3,40);size=np.clip(.43*leg,10,85)
        q=outline[f];q=q[np.isfinite(q).all(1)]
        if len(q)>=12 and visible[f]:
            lo,hi=np.percentile(q,[1,99],axis=0)
            pt=.65*(lo+hi)/2+.35*pt;size=max(size*.66,.59*max(hi-lo))
        box=np.r_[pt-size*1.22,pt+size*1.22]
        result.append((pt,ank-.32*v,box,size))
    return result

def run(pilot=False):
    import torch,torch.nn.functional as F
    from transformers import Sam2VideoModel,Sam2VideoProcessor
    from rinkspace.storage import resolve_asset
    from joint_evidence import PROJECT
    cv2.setNumThreads(1);torch.set_num_threads(2)
    md=resolve_asset(PROJECT,PROJECT/'models/cache/sam2.1-hiera-tiny')
    net=Sam2VideoModel.from_pretrained(str(md),local_files_only=True).eval().requires_grad_(False).to('cuda')
    proc=Sam2VideoProcessor.from_pretrained(str(md),local_files_only=True);pre=read_json(md/'preprocessor_config.json')
    mean=torch.tensor(pre['image_mean'],device='cuda')[:,None,None];std=torch.tensor(pre['image_std'],device='cuda')[:,None,None]
    pts,body,region,visible=inputs();source=read_json(ROOT/'image_method.json')
    movie=SourceVideo(source['source'],(1,12800));n=len(pts);dest=ROOT/'visible_boot_masks';dest.mkdir(exist_ok=True)
    from runner_boot_cache import identity,folder,complete
    key,metadata=identity(__file__,md)
    if not pilot:dest=folder(key);dest.mkdir(exist_ok=True)
    receipts=read_json(dest/'provenance.json')['chunks'] if (dest/'provenance.json').exists() else {}
    if pilot:jobs=[(i,i+1) for i in [round((t-22.12)*50) for t in (48.08,48.14,48.18,48.72,48.78,57.94,67.26,160.68)]]
    else:jobs=[(i,min(i+160,n)) for i in range(0,n,160)]
    for a,b in jobs:
        path=dest/f'{a:05}_{b:05}.npz'
        if path.exists():
            if receipts.get(path.name)==digest(path):continue
            if path.name not in receipts:
                try:
                    with np.load(path) as saved:
                        if saved['quality'].shape==(b-a,2,9) and np.array_equal(saved['pts'],pts[a:b]) and 'ambiguous' in saved:continue
                except (OSError,ValueError):pass
        verts=np.full((b-a,2,64,2),np.nan,'f4');quality=np.zeros((b-a,2,9),'f4')
        contrast=np.zeros((b-a,2,64),'f4');ambiguous=np.zeros_like(contrast,dtype=bool)
        for i in range(a,b):
            rgb=movie.read(int(pts[i]));h,w=rgb.shape[:2];feet=prompts(body[i],region[i],visible[i])
            foot_ids=[f for f,v in enumerate(feet) if v is not None and 0<v[0][0]<w and 0<v[0][1]<h]
            if not foot_ids:continue
            boxes=np.array([feet[f][2] for f in foot_ids]);lo=np.maximum([0,0],boxes[:,:2].min(0).astype(int)-10);hi=np.minimum([w,h],np.ceil(boxes[:,2:].max(0)).astype(int)+11)
            if (hi-lo).min()<12:continue
            cut=rgb[lo[1]:hi[1],lo[0]:hi[0]];H,W=cut.shape[:2]
            session=proc.init_video_session(inference_device='cuda',inference_state_device='cuda',processing_device='cpu',video_storage_device='cpu',dtype=torch.float32)
            for f in foot_ids:
                pt,calf,box,size=feet[f];pr=[pt,calf];labels=[1,0]
                other=feet[1-f]
                if other is not None and np.linalg.norm(pt-other[0])>size*.80:pr.append(other[0]);labels.append(0)
                box=box-np.r_[lo,lo];box=np.clip(box,[0,0,0,0],[W-1,H-1,W-1,H-1])
                proc.add_inputs_to_inference_session(session,frame_idx=0,obj_ids=f+1,original_size=(H,W),
                    input_boxes=[[box.tolist()]],input_points=[[(np.array(pr)-lo).tolist()]],input_labels=[[labels]])
            session.obj_with_new_inputs=[f+1 for f in foot_ids]
            size=(pre['size']['width'],pre['size']['height'])
            tile=cv2.resize(cut,size,interpolation=cv2.INTER_LINEAR)
            frame=(torch.from_numpy(tile.copy()).permute(2,0,1).to('cuda',dtype=torch.float32)*pre['rescale_factor']-mean)/std
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                result=net(inference_session=session,frame=frame,frame_idx=0)
                masks=(F.interpolate(result.pred_masks.float(),(H,W),mode='bilinear',align_corners=False)[:,0]>0).cpu().numpy()
            for slot,(f,mask) in enumerate(zip(result.object_ids,masks)):
                f=int(f)-1;pt,_,_,d=feet[f];contours,_=cv2.findContours(mask.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
                if not contours:continue
                target=pt-lo;cont=min(contours,key=lambda c:-cv2.pointPolygonTest(c,tuple(float(x) for x in target),True));p=cont[:,0]
                if len(p)<12:continue
                x,y,bw,bh=cv2.boundingRect(cont);area=cv2.contourArea(cont)
                if not (.10*d*d<area<4.6*d*d and max(bw,bh)<3.0*d):continue
                # Discard a clipped/leg-merged segmentation. Keep the material identity of the
                # outline unassigned. Whether a thin runner is included is decided by the second stage.
                if x<1 or y<1 or x+bw>=W or y+bh>=H:continue
                length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack((p,p[:1])),axis=0),axis=1))]
                step=np.linspace(0,length[-1],64,endpoint=False);id0=np.minimum(len(p)-1,np.searchsorted(length,step,'right')-1)
                edge=p[id0];verts[i-a,f]=edge+lo
                interior=cut[mask].astype(float);light=float(np.median(interior.mean(1)));chroma=float(np.median(np.ptp(interior,axis=1)))
                other=masks[1-slot] if len(masks)==2 else np.zeros_like(mask)
                around=cv2.dilate(other.astype('u1'),np.ones((5,5),'u1'))
                ambiguous[i-a,f]=around[edge[:,1],edge[:,0]]!=0
                quality[i-a,f]=[area,bw,bh,d,cv2.pointPolygonTest(cont,tuple(float(x) for x in target),True),length[-1],light,chroma,np.sum(other&mask)/max(1,mask.sum())]
                tangent=np.roll(edge,-1,axis=0)-np.roll(edge,1,axis=0)
                norm=tangent[:,::-1]*[-1,1];norm=norm/np.maximum(1,np.linalg.norm(norm,axis=1,keepdims=True))
                def pixel(sign):
                    xy=np.clip(np.rint(edge+sign*norm*2).astype(int),0,[W-1,H-1])
                    return cut[xy[:,1],xy[:,0]].astype(float)
                contrast[i-a,f]=np.linalg.norm(pixel(1)-pixel(-1),axis=1)
            if pilot:
                shown=cut.copy()
                for f in foot_ids:
                    pp=verts[i-a,f]
                    if np.isfinite(pp).all():cv2.polylines(shown,[np.rint(pp-lo).astype('i4')],True,[(255,141,31),(42,146,255)][f],1,cv2.LINE_AA)
                Image.fromarray(shown).resize((400,round(400*H/W))).save(dest/f'original_{i}.png')
        temp=path.with_suffix('.pending.npz')
        np.savez_compressed(temp,pts=pts[a:b],contour=verts,quality=quality,contrast=contrast,ambiguous=ambiguous)
        temp.replace(path)
        print('visible boots',a,b,int((quality[:,:,0]>0).sum()),flush=True)
    movie.close()
    if not pilot:complete(dest,key,metadata,pts)
if __name__=='__main__':run('--pilot' in sys.argv)
