"""Estimate native joint and boot paths from pixels, separately within each shot."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .action_clip_input import _sha256
from .programme_seed import write_packet
from .programme_source_motion import JOINTS


def estimate(out,initial):
    folder=initial.with_suffix('')
    with np.load(folder/'source_motion.npz') as z:
        motion=z['motion'];quality=z['weight'];pts=z['pts'];lag=z['lag4'];weight4=z['weight4']
        source_hash=str(z['source_sha256'])
        if str(z['parameter_sha256'])!=_sha256(initial):raise ValueError('Wrong material data')
    with np.load(folder/'support_templates.npz') as z:
        np.testing.assert_array_equal(pts,z['pts']);support=z['uv'];confidence=z['quality']
    targets=[];scores=[];start=0
    for file in sorted(folder.glob('s??.npz')):
        with np.load(file) as z:
            ids=z['pts'];n=len(ids);uv=z['joint55_uv'][:,JOINTS];skate=z['skate6_uv']
        span=slice(start,start+n);np.testing.assert_array_equal(pts[span],ids)
        nodes=np.concatenate((uv,skate.reshape(n,12,2)),1)
        with np.load(out/'subject_review'/(file.stem+'_limbs.npz')) as z:raw=np.nan_to_num(z['whole'])
        with np.load(out/'subject_review'/(file.stem+'_wide_mask.npz')) as z:size=z['roi'][:,2]
        # Detector joint centres and physical hinges differ systematically.
        # Discard gross identity conflicts, and compare the motion of each
        # landmark across time without treating that offset as a body velocity.
        absolute=nodes.copy();aw=np.zeros(nodes.shape[:2]);joint_obs={15:0,16:5,17:6,18:7,19:8,20:9,21:10,4:13,5:14,7:15,8:16}
        for source_joint,detector in joint_obs.items():
            k=list(JOINTS).index(source_joint)
            if source_joint==15:continue
            xy=raw[:,detector,:2];dq=xy-nodes[:,k]
            conf=np.clip((raw[:,detector,2]-1.9)/2.8,0,1)
            # Reject improbable assignments; an occasional misplaced model
            # node should still be able to move to a clearly visible limb.
            conf*=np.exp(-.5*(np.linalg.norm(dq,axis=1)/(.06*size+9))**2)
            slow=gaussian_filter1d(conf[:,None]*dq,8,axis=0)/gaussian_filter1d(conf,8)[:,None].clip(.01)
            absolute[:,k]=xy-.66*slow;aw[:,k]=conf
        for side in (0,1):
            toe=raw[:,17+side*3:19+side*3,:2].mean(1);heel=raw[:,19+side*3,:2]
            conf=np.clip((raw[:,17+side*3:20+side*3,2].min(1)-1.75)/2.9,0,1)
            for node,xy in [(1,toe),(2,heel)]:
                k=len(JOINTS)+side*6+node;dq=xy-nodes[:,k]
                weight=conf*np.exp(-.5*(np.linalg.norm(dq,axis=1)/(.05*size+8))**2)
                slow=gaussian_filter1d(weight[:,None]*dq,8,axis=0)/gaussian_filter1d(weight,8)[:,None].clip(.01)
                absolute[:,k]=xy-.75*slow;aw[:,k]=weight
            k=len(JOINTS)+side*6+4;valid=confidence[span,side]>0
            absolute[valid,k]=support[span,side][valid];aw[valid,k]=confidence[span,side][valid]*7
        inside=((nodes>[2,2])&(nodes<[1917,1077])).all(2)
        aw*=inside
        first=diags([-1.,1.],[0,1],shape=(n-1,n)).tocsr()
        fourth=diags([-1.,1.],[0,4],shape=(n-4,n)).tocsr()
        third=diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n)).tocsr()
        paths=[];weights=[]
        for k in range(nodes.shape[1]):
            original=nodes[:,k];source=absolute[:,k];a=aw[:,k];image_step=motion[span][1:,k];long=lag[span][4:,k]
            w=quality[span][1:,k];l=weight4[span][4:,k].copy()
            # All four-exposure test links whose arrival index is a multiple
            # of seven remain excluded, including from this path solve.
            l[np.arange(start+4,start+n)%7==0]=0.
            point=original
            for _ in range(4):
                prior=.05/np.maximum(1,np.linalg.norm(point-original,axis=1)/10)
                abs_w=1.35*a/np.maximum(1,np.linalg.norm(point-source,axis=1)/9)
                vel_w=3.8*w/np.maximum(1,np.linalg.norm(first@point-image_step,axis=1)/4)
                longer_w=1.25*l/np.maximum(1,np.linalg.norm(fourth@point-long,axis=1)/6)
                jerk_w=1.65/np.maximum(1,np.linalg.norm(third@point,axis=1)/4)
                terms=diags(prior+abs_w)+first.T@diags(vel_w)@first+fourth.T@diags(longer_w)@fourth+third.T@diags(jerk_w)@third
                rhs=prior[:,None]*original+abs_w[:,None]*source+first.T@(vel_w[:,None]*image_step)+fourth.T@(longer_w[:,None]*long)
                point=spsolve(terms.tocsc(),rhs)
            paths.append(point);weights.append(np.maximum.reduce((.18*inside[:,k],np.r_[0.,w],np.minimum(a,1.))))
        targets.append(np.stack(paths,1));scores.append(np.stack(weights,1));start+=n
    write_packet(folder/'material_paths.npz',pts=pts,uv=np.concatenate(targets),weight=np.concatenate(scores),
                 source_sha256=source_hash,parameter_sha256=_sha256(initial))
