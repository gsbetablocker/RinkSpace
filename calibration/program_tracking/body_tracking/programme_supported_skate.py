"""Fit a supported spin against corrected source identities with an upright rigid skate."""
import json

import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_rotation_fit import rotz
from .programme_seed import log, write_packet
from .programme_subject_evidence import load as load_subject
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, make_quat, quat_matrices
from .programme_world_player import equipment


def fit(reg, out, path, manifest, reads, support, version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(x):
        return torch.as_tensor(x, device='cuda', dtype=torch.float32)

    doc,pts,shots,cam=calibration(reg)
    fn=ProgrammeMotion(path)
    p=fn.packet.copy()
    p.update(identity_evidence_manifest=str(manifest),identity_evidence_sha256=_sha256(manifest))
    evidence=load_subject(p,out,pts,cam.shot_ids)
    material=json.loads(reads.read_text(encoding='utf8'))
    holds=json.loads(support.read_text(encoding='utf8'))
    if any(d['source_sha256']!=doc['source']['sha256'] for d in (material,holds)):
        raise ValueError('Different source for supported spin fit')
    sel=evidence['ids']
    a,b=sel[[0,-1]]
    ix=np.arange(a-15,b+16)
    if len(set(cam.shot_ids[ix]))!=1:
        raise ValueError('One continuous camera view is required')
    active=[e for e in holds['spin_holds'] if e['range'][0]<fn.times[b] and e['range'][1]>fn.times[a]]
    if not active or len({e['support'] for e in active})!=1:
        raise ValueError('A named support skate must be visible across this interval')
    stance=('left','right').index(active[0]['support'])
    free=1-stance
    n=len(ix)
    local=quat_matrices(p['local_quaternion'][ix])
    s=fn(fn.times[ix])
    world=s['joints']
    gear=s['skates']
    rotations=s['rotations']
    floor=gear[:,stance,3:,2].min(1)
    scale=cam.info['metres_per_scene_unit']
    local_gear=p['mount_local_m']
    shell=T(equipment(p)[:,:14])
    # Use the shin's forward direction when the uncorrected boot has flipped upside down.
    # This fixes the orientation about the support blade before adjusting body and footprint.
    shin=rotations[:,4+stance]
    forward=shin[:,:,2].copy()
    forward[:,2]=0
    forward/=np.maximum(np.linalg.norm(forward,axis=1,keepdims=True),1e-8)
    world_up=np.broadcast_to([0,0,1.],forward.shape)
    neutral=np.stack((np.cross(world_up,forward),world_up,forward),axis=-1)
    ankle=rotations[:,7+stance]
    repair=ease((.79-ankle[:,2,1])/.53)
    repair=gaussian_filter1d(maximum_filter1d(repair,7),2.2)
    taper=ease(np.minimum(ix-ix[0],ix[-1]-ix)/13.)
    fit_stamps=[item['pts'] for item in material['samples'] if item['role']=='fit']
    last_measured=np.searchsorted(pts,max(fit_stamps))
    taper*=ease((last_measured+10-ix)/9.)
    angle=Rotation.from_matrix(ankle.swapaxes(-1,-2)@neutral).as_rotvec()
    ankle_seed=ankle@Rotation.from_rotvec(repair[:,None]*taper[:,None]*angle).as_matrix()
    base=local[:,:22].copy()
    base[:,7+stance]=shin.swapaxes(-1,-2)@ankle_seed
    bones=p['parents'][:22]
    levels=[];prev=[0];order=[0]
    while prev:
        children=[i for i in range(1,22) if bones[i] in prev]
        if children:
            levels.append(([prev.index(bones[j]) for j in children],children,T(p['rest'][children]-p['rest'][bones[children]])))
            order+=children
        prev=children
    inverse=np.argsort(order)
    state=T(base);mount=T(local_gear)
    # Head centre is a projected material proxy, located above the SMPL-X head joint.
    head_lever=T([0,.055,.012])
    old_head=world[:,15]+rotations[:,15]@head_lever.cpu().numpy()
    old=np.concatenate((world[:,:22],gear.reshape(n,12,3),old_head[:,None]),axis=1)
    def projection(origin):
        uv,j=cam.with_jacobian(origin/scale,ix)
        return T(uv),T(j/scale),T(origin)
    uv,J,centres=projection(old)
    row=T(cam.readout_times(ix))[:,None,None]*((uv[:,:,1:]/1079)-.5).clamp(-.5,.5)
    y0=T(floor);support_xy=T(gear[:,stance,4,:2])
    def basis(step):
        u=np.arange(n)/step
        B=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
        return T(B*taper[:,None])
    B=basis(4.3);RB=basis(5.5)
    control=torch.nn.Parameter(T(np.zeros((B.shape[1],22*3))))
    offset=torch.nn.Parameter(T(np.zeros((RB.shape[1],2))))
    # Restrict knees to the sagittal hinge. Other joints retain the parent solution as a prior.
    axes=np.ones((22,3));axes[[4,5],1:]=0;axes[[10,11]]=0
    axes=T(axes)
    total=np.zeros((n,133,3));total[sel-ix[0]]=evidence['whole']
    support_uv=np.zeros((n,2));support_w=np.zeros(n)
    for idx,mask,roi in zip(sel-ix[0],evidence['mask_bits'],evidence['roi']):
        z=np.unpackbits(mask,axis=-1)
        yy,xx=np.nonzero(z)
        low=yy>=yy.max()-.065*np.ptp(yy)
        support_uv[idx]=roi[:2]+np.array([xx[low].mean()+.5,yy[low].mean()+.5])*roi[2]/len(z)
        support_w[idx]=1.
        # Reject landmarks on the judge and the boards, retaining the original confidence separately.
        dist=cv2.distanceTransform(1-z,cv2.DIST_L2,3)*roi[2]/len(z)
        pix=np.rint((total[idx,:,:2]-roi[:2])*len(z)/roi[2]).astype(int)
        outside=((pix<0)|(pix>=len(z))).any(1)
        x,y=pix.clip(0,len(z)-1).T
        total[idx,:,2]*=np.exp(-.5*(dist[y,x]/20)**2)*(~outside)
    manual=np.zeros((n,3,2));mw=np.zeros((n,3))
    for obs in material['samples']:
        if obs['role']!='fit':
            continue
        i=int(np.searchsorted(pts[ix],obs['pts']))
        if i>=n or pts[ix[i]]!=obs['pts']:
            raise ValueError('Camel source read is on a different exposure')
        for k,key in enumerate(('left_boot_uv','right_boot_uv','head_centre_uv')):
            if obs[key] is not None:
                manual[i,k]=obs[key];mw[i,k]=1
    good=(mw[:,stance]>0)&(support_w>0)
    support_uv-=np.median(support_uv[good]-manual[good,stance],axis=0)
    target=T(total[:,5:17,:2]);confidence=T(total[:,5:17,2].clip(0,1)**2)
    fxy=total[:,17+free*3:20+free*3].mean(1)
    # For ill-observed free boots the body and the independently photographed neighbouring poses remain active.
    free_uv=T(fxy[:,:2]);free_w=T(fxy[:,2]**2)
    sxy,sw,manual,mw=map(T,(support_uv,support_w,manual,mw))
    body_ids=[16,17,18,19,20,21,1,2,4,5,7,8]
    mass_ids=p['mass_ids'];arm=T(p['mass_offsets']);mass=T(p['mass_fraction'])
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        np.testing.assert_array_equal(pts,phase['pts'])
        rotating=T(rotz(-phase['phase'][ix]))
    def err(x,unit):
        return torch.sqrt(1+(x/unit).square().sum(-1))-1
    opt=torch.optim.Adam([control,offset],lr=.024)
    for epoch in range(440):
        d=(B@control).reshape(n,22,3)*axes
        rot=state@axis_angle_to_matrix(d)
        R=[rot[:,:1]];j=[torch.zeros((n,1,3),device='cuda')]
        for pr,ch,rest in levels:
            prev=R[-1][:,pr]
            j.append(j[-1][:,pr]+(prev@rest[:,:,None]).squeeze(-1))
            R.append(prev@rot[:,ch])
        R=torch.cat(R,1)[:,inverse];j=torch.cat(j,1)[:,inverse]
        boot=j[:,[7,8],None]+(R[:,[7,8],None]@mount[...,None]).squeeze(-1)
        foot=boot[:,stance]
        delta=RB@offset
        shift=torch.cat((support_xy+delta-foot[:,4,:2],(y0-foot[:,3:,2].amin(1))[:,None]),1)
        boot=boot+shift[:,None,None];j=j+shift[:,None]
        shell_xyz=j[:,[7,8],None]+(R[:,[7,8],None]@shell[...,None]).squeeze(-1)
        head=j[:,15]+(R[:,15]@head_lever)
        nodes=torch.cat((j,boot.reshape(n,12,3),head[:,None]),1)
        if epoch in (75,180,300):
            uv,J,centres=projection(nodes.detach().cpu().numpy())
        rolling=row*torch.gradient(nodes,spacing=.02,dim=0)[0]
        image=uv+(J@(nodes-centres+rolling)[...,None]).squeeze(-1)
        centres_uv=image[:,22:34].reshape(n,2,6,2)[:,:,:3].mean(2)
        marks=torch.cat((centres_uv,image[:,-1:]),1)
        loss=9.0*(mw*err(marks-manual,3.7)).sum()/mw.sum().clamp_min(1)
        loss+=5.5*(sw*err(centres_uv[:,stance]-sxy,3.0)).mean()
        loss+=4.0*(free_w*err(centres_uv[:,free]-free_uv,4.)).mean()
        loss+=1.7*(confidence*err(image[:,body_ids]-target,5.)).mean()
        low=shell_xyz[:,:,:,2].amin(2)
        loss+=2.3*(low.clamp_max(0)/.0025).square().mean()
        loss+=1.5*((.42-R[:,7+stance,2,1]).clamp_min(0)/.05).square().mean()
        bend=torch.atan2(rot[:,4:6,2,1],rot[:,4:6,1,1])
        loss+=3.5*((-bend-.04).clamp_min(0)/.027).square().mean()
        loss+=.6*(d/.38).square().mean()+.6*(torch.diff(d,n=2,dim=0)/.019).square().mean()
        loss+=.45*(torch.diff(d,dim=0)/.098).square().mean()
        loss+=.80*(torch.diff(shift,n=2,dim=0)/.006).square().mean()
        loss+=.85*(torch.diff(support_xy+delta,n=2,dim=0)/.0028).square().mean()
        loss+=.12*(delta/.25).square().mean()
        centre=((j[:,mass_ids]+(R[:,mass_ids]@arm[...,None])[...,0])*mass[None,:,None]).sum(1)
        acceleration=torch.diff(centre,n=2,dim=0)/.02**2
        loss+=3.2*((-acceleration[:,2]-6.8).clamp_min(0)/1.45).square().mean()
        loss+=.55*(acceleration[:,2]/4.0).square().mean()+.55*(acceleration[:,:2]/7.).square().mean()
        turn_coords=(rotating[:,None]@(nodes[:,[4,5,7,8,15,18,19,20,21,25,27,31,33]]-centre[:,None])[...,None])[...,0]
        loss+=1.7*(torch.diff(turn_coords,n=2,dim=0)/.0075).square().mean()
        loss+=.6*(torch.diff(turn_coords,dim=0)/.048).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if epoch in (195,306,382,418):
            opt.param_groups[0]['lr']*=.52
    if not torch.isfinite(loss):
        raise ValueError('Non-finite supported spin fit')
    q=p['local_quaternion'].copy();root=p['pelvis_world_m'].copy()
    quats=make_quat(rot.detach().cpu().numpy())
    q[ix,:22]=quats
    sign=np.where((q[1:]*q[:-1]).sum(-1)<0,-1.,1.)
    q[1:]*=np.cumprod(sign,axis=0)[...,None]
    root[ix]=shift.detach().cpu().numpy()
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q,pelvis_world_m=root,supported_skate_reads_sha256=_sha256(reads),
                             supported_skate_parent_sha256=_sha256(path)))
    phase=path.with_name(path.stem+'_phase.npz')
    if phase.is_file():
        with np.load(phase) as z:
            np.testing.assert_array_equal(z['pts'],pts)
            write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'filmed_supported_skate',source_s=fn.times[ix[[0,-1]]].tolist(),source_reads=_sha256(reads),
        corrected_exposures=len(sel),parameter_sha256=_sha256(dest))
    return dest
