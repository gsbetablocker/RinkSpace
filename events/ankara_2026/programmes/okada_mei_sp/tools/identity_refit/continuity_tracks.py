"""Bidirectional image-space shoe paths on the original exposure clock."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.interpolate import PchipInterpolator


def spans(mask):
    idx = np.flatnonzero(mask)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []


def interpolate(t, y, valid, hidden, size):
    """Propagate both endpoint positions and velocities in trunk-centred image coordinates."""
    target = np.zeros_like(y)
    certainty = np.zeros(len(t))
    endpoints = np.full((len(t),2),-1,dtype=int)
    for group in spans(hidden):
        a,b = int(group[0]),int(group[-1])
        left = np.flatnonzero(valid[:a])
        right = np.flatnonzero(valid[b+1:])+b+1
        if len(left)<2 or len(right)<2:
            continue
        lo,hi = left[-1],right[0]
        # The longer the unsupported arc, the less the interpolated shape can say about it.
        seconds = t[hi]-t[lo]
        if seconds > 1.20 or t[lo]-t[left[-2]]>.16 or t[right[1]]-t[hi]>.16:
            continue
        pre=left[(t[lo]-t[left])<=.16][-5:]
        post=right[(t[right]-t[hi])<=.16][:5]
        support=np.r_[pre,post]
        pred=PchipInterpolator(t[support],y[support],axis=0)(t[group])
        target[group]=pred
        # Pairs with long gaps get progressively wider error bands near the middle.
        interior=np.minimum(t[group]-t[lo],t[hi]-t[group])
        certainty[group]=1./(1.+(interior/.115)**2+(seconds/.65)**2)
        endpoints[group]=[lo,hi]
    return target,certainty,endpoints


def build(ledger, shoes, output, source_sha):
    with np.load(ledger) as z:
        pts=z['pts']; order=z['model_joint_ids'].argsort(1)
        joints=np.take_along_axis(z['uv'],order[:,:,None],axis=1)
        use=np.take_along_axis(z['use'],order,axis=1)
    with np.load(shoes) as z:
        np.testing.assert_array_equal(pts,z['source_pts'])
        if str(z['source_video_sha256'])!=source_sha:
            raise ValueError('Mismatched shoe source')
        region=z['region']; visible=z['visible']&(z['role']==1)
        overlap=z['source_pair_overlap'];partial=z['partial_boundary'];shots=z['shot_ids']
    n=len(pts); seconds=(pts-pts[0])/12800.
    obs=(np.max(np.nan_to_num(region,nan=-1.e6),axis=2)+np.min(np.nan_to_num(region,nan=1.e6),axis=2))*.5
    has_region=np.isfinite(region).any(axis=(2,3))
    src=(joints[:,11]+joints[:,12])*.5
    scale=np.linalg.norm(src-.5*(joints[:,5]+joints[:,6]),axis=1)
    near=np.linalg.norm(joints[:,15]-joints[:,16],axis=1)<np.maximum(16.,scale*.32)
    ambiguous=(overlap>=.08)|near
    image=np.zeros((n,2,2));weight=np.zeros((n,2));brackets=np.full((n,2,2),-1,dtype=int)
    direct=np.zeros((n,2),bool); anchor=np.zeros((n,2),bool)
    validation=[]; proxy=np.zeros_like(image)
    for ids in spans(np.ones(n,bool)):
        sections=np.split(ids,np.flatnonzero(shots[1:]!=shots[:-1])+1)
        for ii in sections:
            origin=median_filter(src[ii],size=(3,1),mode='nearest')
            size=np.maximum(25.,median_filter(scale[ii],size=9,mode='nearest'))
            ank=(joints[ii,15:17]-origin[:,None])/size[:,None,None]
            box=(obs[ii]-origin[:,None])/size[:,None,None]
            for f in range(2):
                clear=visible[ii,f]&has_region[ii,f]&~partial[ii,f]&~ambiguous[ii]
                # An assigned anatomical ankle is an additional anchor when the shoe contour is partial.
                # Estimate ankle-to-shoe-centre offset from the nearest separated views in this shot.
                measured=np.flatnonzero(clear&use[ii,15+f])
                if len(measured)<2:
                    continue
                residual=box[measured,f]-ank[measured,f]
                residual=median_filter(residual,size=(5,1),mode='nearest')
                offset=np.column_stack([np.interp(seconds[ii],seconds[ii[measured]],x) for x in residual.T])
                proxy[ii,f]=origin+(ank[:,f]+offset)*size[:,None]
                opposite=np.linalg.norm(box[:,f]-ank[:,1-f]-offset,axis=1)
                same=np.linalg.norm(box[:,f]-ank[:,f]-offset,axis=1)
                # Disagreement with the separate shin/ankle correspondence weakens the contour identity.
                clear&=(same<.50)&(same<opposite+.05)
                reliable_ankle=use[ii,15+f]&use[ii,13+f]&~ambiguous[ii]&(size>30)
                points=np.where(clear[:,None],box[:,f],ank[:,f]+offset)
                valid=clear|reliable_ankle
                direct[ii,f]=clear;anchor[ii,f]=valid
                hidden=~valid
                pred,w,ends=interpolate(seconds[ii],points,valid,hidden,size)
                test=ends[:,0]>=0
                image[ii,f]=origin+np.where(valid[:,None],points,pred)*size[:,None]
                # Only true full contours get direct shoe-centre weight; ankle-only rows
                # serve as boundary conditions at reduced weight and stay identified as proxies.
                weight[ii,f]=np.where(clear,1.,np.where(reliable_ankle,.35,w*.68))
                idx=np.flatnonzero(test)
                brackets[ii[idx],f]=ii[ends[idx]]
                # Withhold contiguous separated contours on both sides of a synthetic gap.
                for run in spans(clear):
                    for start in range(2,len(run)-7,21):
                        omit=run[start:start+5];admit=valid.copy();admit[omit]=False
                        hidden=np.zeros(len(ii),bool);hidden[omit]=True
                        held,hweight,_=interpolate(seconds[ii],points,admit,hidden,size)
                        k=omit[hweight[omit]>0]
                        if len(k):validation.extend((np.linalg.norm(held[k]-box[k,f],axis=1)*size[k]).tolist())
    output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output,pts=pts,source_sha256=source_sha,shots=shots,target=image,weight=weight,
        envelopes=brackets,direct=direct,anchor=anchor,ambiguous=ambiguous,overlap=overlap,normalized_ankle_proxy=proxy,
        hidden_validation_px=validation)
    print(json.dumps(dict(exposures=n,ambiguous=int(ambiguous.sum()),direct=int(direct.sum()),
        inferred=int((brackets[:,:,0]>=0).sum()),masked_visible=len(validation),masked_px=np.percentile(validation,[50,95]).tolist())))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('ledger','shoes','output'):parser.add_argument(key,type=Path)
    parser.add_argument('source_sha')
    build(**vars(parser.parse_args()))
