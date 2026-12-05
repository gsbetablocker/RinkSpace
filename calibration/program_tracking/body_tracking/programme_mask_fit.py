"""Use visible source contours and posed body/boot surface samples in the joint fit."""
import cv2
import numpy as np
from .body_prior import SMPLX_MODEL
from .programme_world_player import equipment


def load_fields(out,names,pts,whole,raw,*,extended=False):
    masks=[];rois=[];edges=[];quality=[];offset=0
    for name in names:
        with np.load(out/'subject_review'/(name+('_wide_mask.npz' if extended else '_mask.npz'))) as z:
            n=len(z['pts']);np.testing.assert_array_equal(z['pts'],pts[offset:offset+n])
            crops=z['roi'];conf=z['quality'];packed=z['mask_bits']
        for i,(bits,r,score) in enumerate(zip(packed,crops,conf)):
            mask=np.unpackbits(bits,axis=-1)
            d=cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            if contours:
                selected=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
                contour=selected[np.linspace(0,len(selected),96,endpoint=False).astype(int)]
                contour=r[:2]+(contour+.5)*r[2]/len(mask)
            else:contour=np.zeros((96,2));score=0
            masks.append(d.astype(np.float16))
            rois.append(r);edges.append(contour);quality.append(score)
            # A confident joint on the surrounding boards is not an observation of the athlete.
            for obs in (whole[offset+i],raw[offset+i]):
                uv=obs[:,:2];xy=np.nan_to_num((uv-r[:2])*len(mask)/r[2],nan=-4).astype(int)
                ix=xy.clip(0,len(mask)-1);outside=(xy!=ix).any(1)
                error=d[ix[:,1],ix[:,0]]*r[2]/len(mask)
                if score>.65:
                    weight=np.exp(-np.maximum(0,error-r[2]*.018)**2/(2*(.038*r[2])**2))
                    obs[:,2]*=np.where(outside,.14,weight)
        offset+=n
    return dict(field=np.stack(masks),roi=np.stack(rois),contour=np.stack(edges),quality=np.asarray(quality))


def mesh_samples(beta,rest,count=290):
    with np.load(SMPLX_MODEL) as z:
        v=z['v_template']+np.einsum('vck,k->vc',z['shapedirs'][:,:,:10],beta)
        w=z['weights']
    influence=w.argmax(1)
    allowed=np.flatnonzero(~np.isin(influence,[7,8,10,11]))
    pts=v[allowed]
    chosen=[int(np.argmax(pts[:,1]))];dist=np.full(len(pts),np.inf)
    for _ in range(count-1):
        dist=np.minimum(dist,((pts-pts[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(dist)))
    ids=allowed[chosen]; idx=np.argsort(w[ids],axis=1)[:,-3:]
    weights=np.take_along_axis(w[ids],idx,axis=1);weights/=weights.sum(1,keepdims=True)
    return idx,v[ids,None]-rest[idx],weights


def make_factor(data,sl,shape,mount,project,T,samples,occlusion):
    import torch
    from torch.nn.functional import grid_sample
    dist=T(data['field'][sl].astype(np.float32))[:,None]
    roi=T(data['roi'][sl]);contour=T(data['contour'][sl])
    obs_weight=T(np.clip((data['quality'][sl]-.55)/.24,0,1))
    occ=T(occlusion[sl]);left_top=roi[:,:2];size=roi[:,2:]
    indices,offset,weight=samples
    skin=T(offset);weight=T(weight);boot_local=T(equipment(mount)[:,:14])
    def surface(j,r):
        pts=(j[:,indices]+(r[:,indices]@skin[:,:,:,None]).squeeze(-1))
        pts=(pts*weight[None,:,:,None]).sum(2)
        boot=j[:,[7,8],None]+torch.einsum('nfij,fvj->nfvi',r[:,[7,8]],boot_local)
        return torch.cat((pts,boot.flatten(1,2)),1)
    def factor(points,rolling):
        # Use native pixel distances. Evidence beyond the image crop has no visibility.
        uv=project(points)+rolling
        grid=2*(uv-left_top[:,None])/size[:,None]-1
        d=grid_sample(dist,grid[:,:,None],mode='bilinear',padding_mode='border',align_corners=False)[:,0,:,0]
        d=d*size/dist.shape[-1]
        visible=(uv[:,:,0]>1)&(uv[:,:,0]<1918)&(uv[:,:,1]>1)&(uv[:,:,1]<1078)
        # In the near-board shot the opaque fascia cuts off the athlete; image-to-model still applies.
        outside=torch.relu(d-.014*size)*visible
        outside=outside.mean(1)
        gaps=torch.cdist(contour,uv).amin(2)
        valid=(contour[:,:,0]>4)&(contour[:,:,0]<1916)&(contour[:,:,1]>4)&(contour[:,:,1]<1075)
        excess=torch.relu(gaps-.023*size)*valid
        # Upper tail keeps a long free blade or a hand from disappearing into a body-wide average.
        miss=.5*excess.mean(1)+.5*excess.topk(12,dim=1).values.mean(1)
        return (obs_weight*(miss+outside*(1-occ))).sum()/obs_weight.sum().clamp_min(1.)
    return surface,factor
