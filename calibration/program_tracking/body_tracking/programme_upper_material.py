"""Fit visible shoulders, forearms and fingers continuously without moving either skate."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .action_clip_input import _sha256
from .programme_seed import log,write_packet
from .programme_source_motion import JOINTS
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk


def fit(reg,out,path,evidence,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    doc,pts,shots,cam=calibration(reg);fn=ProgrammeMotion(path);packet=fn.packet
    matrices=quat_matrices(packet['local_quaternion']);p=packet['pelvis_world_m'];rest=packet['rest'];parents=packet['parents']
    j,gr,g,_=evaluate_fk(p,matrices,packet,packet['mount_local_m']);n=len(p);scale=cam.info['metres_per_scene_unit']
    def T(value):return torch.as_tensor(value,dtype=torch.float32,device='cuda')
    upper=[12,13,14,15,16,17,18,19,20,21,*range(25,55)]
    bones=[16,17,18,19,20,21,*range(25,55)]
    detector=[5,6,7,8,9,10]
    for wrist in (91,112):
        for base in (5,9,17,13,1):detector.extend([wrist+base+i for i in range(3)])
    frames=np.arange(n);stored=[];observed=[];scores=[];op=np.zeros(n,bool)
    for shot in shots:
        with np.load(out/'subject_review'/(shot+'_limbs.npz')) as z:raw=np.nan_to_num(z['whole']);source=z['raw']
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:uv=z['joint55_uv'];ix=np.searchsorted(pts,z['pts'])
        with np.load(out/'subject_review'/(shot+'_wide_mask.npz')) as z:size=z['roi'][:,2]
        seen=raw[:,detector,:2].copy();w=np.clip((raw[:,detector,2]-1.7)/2.8,0,1)
        for s in (0,1):
            wrist=raw[:,91+21*s,:2];wrist_score=raw[:,91+21*s,2]
            same=np.exp(-.5*(np.linalg.norm(wrist-seen[:,4+s],axis=1)/(5+.023*size))**2)
            seen[:,4+s]=.70*seen[:,4+s]+.30*wrist
            w[:,4+s]*=same*np.clip((wrist_score-1.45)/2,0,1)
            w[:,6+15*s:21+15*s]*=w[:,4+s,None]
            for k in [s,s+2]:
                agreement=np.linalg.norm(seen[:,k]-source[:,detector[k],:2],axis=1)
                w[:,k]*=.25+.75*np.nan_to_num(np.exp(-.5*(agreement/(size*.04+6))**2))
        inside=((seen>[2,2])&(seen<[1917,1077])).all(2)
        w*=inside
        if shot!=shots[0]:
            w*=np.exp(-.5*(np.linalg.norm(seen-uv[:,bones],axis=2)/(13+.064*size[:,None]))**2)
        else:op[ix]=True
        # Retain stable differences between anatomical hinge locations and
        # visible landmarks. A clear arm outside the fitted limb is refitted.
        shift=seen-uv[:,bones]
        bias=gaussian_filter1d(w[:,:,None]*shift,9,axis=0)/gaussian_filter1d(w,9,axis=0)[:,:,None].clip(.02)
        factor=np.r_[[.65]*2,[.22]*4,[.52]*30]
        if shot==shots[0]:factor=np.r_[[.24]*2,[.04]*4,[.25]*30]
        shift-=np.clip(bias,-11.,11.)*factor[None,:,None]
        stored.append(uv);observed.append(shift);scores.append(w)
    canvas=T(np.concatenate(stored));signal=T(np.concatenate(observed));weight=T(np.concatenate(scores))
    with np.load(evidence.with_suffix('')/'source_motion.npz') as z:
        if str(z['source_sha256'])!=doc['source']['sha256']:raise ValueError('Wrong image flow')
        track=[list(JOINTS).index(k) for k in bones[:6]];flow=T(z['motion'][:,track]);sure=T(z['weight'][:,track])
    _,jac=cam.with_jacobian(j/scale,frames);J=T(jac/scale)
    row=T(cam.readout_times(frames)[:,None]*np.clip(np.concatenate(stored)[:,:,1]/1079-.5,-.5,.5))
    ori=T(matrices);initial=T(j-p[:,None]);op_tensor=T(op.astype(float))
    delta=torch.nn.Parameter(T(np.zeros((n,len(upper),3))))
    map_={k:i for i,k in enumerate(upper)};idx=[map_.get(k,len(upper)) for k in range(55)]
    root_pass=T(np.zeros((n,1,3)))
    layers=[[0]]
    while layers[-1]:layers.append([k for k in range(1,55) if parents[k] in layers[-1]])
    schedule=[(cur,[old.index(parents[k]) for k in cur],T(rest[cur]-rest[parents[cur]])) for old,cur in zip(layers,layers[1:]) if cur]
    reorder=np.argsort(np.concatenate(layers[:-1]));opt=torch.optim.Adam([delta],lr=.018)
    pose_sigma=T([.20 if b<16 else .42 if b<22 else .25 for b in upper])
    for iteration in range(225):
        rot=ori@axis_angle_to_matrix(torch.cat((delta,root_pass),1)[:,idx]);rr=[rot[:,:1]];xyz=[initial[:,:1]]
        for cur,ind,distance in schedule:
            a=rr[-1][:,ind];xyz.append(xyz[-1][:,ind]+(a@distance[:,:,None]).squeeze(-1));rr.append(a@rot[:,cur])
        pos=torch.cat(xyz,1)[:,reorder];d=pos-initial
        v=torch.cat((d[1:2]-d[:1],.5*(d[2:]-d[:-2]),d[-1:]-d[-2:-1]))/.02
        pix=(J@(d+row[:,:,None]*v)[:,:,:,None]).squeeze(-1)
        du=pix[:,bones]-signal;res=torch.sqrt(1+du.square().sum(-1)/4.**2)-1
        loss=3.3*(weight*res).sum()/weight.sum()+1.25*(weight[:,:6]*res[:,:6]).sum()/weight[:,:6].sum()
        loss+=2.5*(weight*res*op_tensor[:,None]).sum()/(weight*op_tensor[:,None]).sum()
        anchor=pix[:,bones].square().sum(-1);loss+=.70*(torch.sqrt(1+anchor/6.**2)-1).mean()
        anchor=pix[:,[12,15,22,23,24]].square().sum(-1);loss+=(torch.sqrt(1+anchor/3.**2)-1).mean()
        uv=canvas[:,bones[:6]]+pix[:,bones[:6]]
        err=(uv[1:]-uv[:-1]-flow[1:]).square().sum(-1)
        loss+=1.7*((torch.sqrt(1+err/2.4**2)-1)*sure[1:]).sum()/sure[1:].sum()
        step=rot[1:,upper]@rot[:-1,upper].transpose(-1,-2)
        loss+=.75*torch.diff(step,dim=0).square().sum((-1,-2)).mean()/(2*.065**2)
        loss+=.24*(step-torch.eye(3,device='cuda')).square().sum((-1,-2)).mean()/(2*.15**2)
        loss+=.62*(delta.square().sum(-1)/pose_sigma.square()).mean()
        loss+=.4*torch.diff(d[:,bones],n=2,dim=0).square().sum(-1).mean()/.0035**2
        opt.zero_grad();loss.backward();opt.step()
        if iteration in (95,150,194):
            for group in opt.param_groups:group['lr']*=.45
    updated=matrices.copy();updated[:,upper]=(ori[:,upper]@axis_angle_to_matrix(delta)).detach().cpu().numpy()
    if not np.isfinite(updated).all():raise ValueError('Nonfinite upper-body pose')
    dest=path.parent/(version+'.npz');write_packet(dest,**dict(packet,local_quaternion=make_quat(updated)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'upper_native_motion',frames=n,path=str(dest),sha256=_sha256(dest));return dest
