"""Recover a time-coherent rigid rocker from native side and end views."""
import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_held_pose import ease,place_leg
from .programme_seed import write_packet,log
from .programme_visible_rocker import lifted_chord_seed
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,evaluate_fk,make_quat,quat_matrices
from .programme_world_player import equipment


def source_curves(doc,clock,photo,traced):
    """Propagate the labelled chord relative to the photographed boot while it travels."""
    groups={}
    for row in doc['samples']:
        if row['role']=='fit':
            key=(row['shot'],row['foot'],row['action'])
            groups.setdefault(key,[]).append(row)
    for (_,label,action),marks in groups.items():
        foot=int(label=='right');marks=sorted(marks,key=lambda r:r['pts']);ix=np.searchsorted(clock,[r['pts'] for r in marks])
        if not np.array_equal(clock[ix],[r['pts'] for r in marks]):raise ValueError('Rocker read off the native clock')
        for part in np.split(np.arange(len(ix)),np.where(np.diff(ix)>27)[0]+1):
            if len(part)<2:continue
            anchor=ix[part];selected=[marks[k] for k in part];ids=np.arange(anchor[0],anchor[-1]+1)
            pair=np.array([r['ends_uv'] for r in selected])
            observed=photo[:,[15+foot,17+3*foot,18+3*foot,19+3*foot],:2]
            centre=np.median(observed[ids],axis=1)
            for k in range(2):
                use=np.isfinite(centre[:,k])
                if use.sum()>1:centre[:,k]=np.interp(ids,ids[use],centre[use,k])
                else:centre[:,k]=np.interp(ids,anchor,pair[:,:,k].mean(1))
            centre=gaussian_filter1d(centre,1.3,axis=0,mode='nearest')
            residual=pair-centre[anchor-ids[0],None]
            path=centre[:,None]+PchipInterpolator(anchor,residual,axis=0)(ids)
            # Original texture tracked in both directions is stronger than pure
            # time interpolation where the material is resolved in both images.
            traced_pair=traced['ends'][ids,foot];weight=traced['weight'][ids,foot].copy()
            flip=np.linalg.norm(traced_pair[:,::-1]-path,axis=(1,2))<np.linalg.norm(traced_pair-path,axis=(1,2))
            traced_pair=np.where(flip[:,None,None],traced_pair[:,::-1],traced_pair)
            weight*=np.exp(-.5*(np.linalg.norm(traced_pair-path,axis=2).mean(1)/12.)**2)
            path+=weight[:,None,None]*(traced_pair-path)
            path[anchor-ids[0]]=pair
            yield action,foot,ids,path,anchor,selected[0]['kind']=='ends'


def fit(reg,out,path,reads,photo_file,traced_file,version,*,additional=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    model=ProgrammeMotion(path);p=dict(model.packet);rec,pts,_,cam=calibration(reg);t=model.times
    doc=json.loads(reads.read_text(encoding='utf8'));scale=cam.info['metres_per_scene_unit']
    if doc['source_sha256']!=rec['source']['sha256'] or doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Mismatched rocker source')
    with np.load(photo_file) as z:
        np.testing.assert_array_equal(pts,z['pts']);photo=z['photo']
    with np.load(traced_file) as z:
        traced=dict(z);np.testing.assert_array_equal(pts,z['pts'])
        if _sha256(reads) not in z['reads_sha256']:raise ValueError('Texture traces must start at these photographed ends')
    p['local_quaternion']=p['local_quaternion'].copy();root=p['pelvis_world_m'].copy();allrot=quat_matrices(p['local_quaternion'])
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def mv(r,v):return (r@v[...,None])[...,0]
    stats=[]
    occupied=np.zeros(len(t),bool)
    for action,side,ii,curve,anchors,directed in source_curves(doc,pts,photo,traced):
        ids=np.arange(max(0,ii[0]-14),min(len(t),ii[-1]+16));sec=t[ids];gain=ease(np.minimum((sec-sec[0])/.25,(sec[-1]-sec)/.25))
        occupied[ids]=True
        orig=model(sec);J0=orig['joints'];R0=orig['rotations'];G=orig['skates'];P=J0[:,7+side];rot=R0[:,7+side]
        mat=p['mount_local_m'][side];shell=equipment(p)[side,:14];skin0=P[:,None]+np.einsum('nij,kj->nki',rot,shell)
        mount=np.r_[mat,shell];X=P[:,None]+np.einsum('nij,kj->nki',rot,mount)
        U,JJ=cam.with_jacobian(X/scale,ids);jac=JJ/scale
        labels=[(i-ids[0],dict(ends_uv=pair,heel_first=directed)) for i,pair in zip(ii,curve)]
        seed=lifted_chord_seed(sec,labels,jac[:,4],mat,R0[:,4+side],rot,gain)
        d0=Rotation.from_matrix(rot.swapaxes(-1,-2)@seed).as_rotvec()
        d=torch.nn.Parameter(T(d0));dp=torch.nn.Parameter(T(np.zeros_like(P)))
        opt=torch.optim.Adam([d,dp],lr=.005)
        base=T(rot);ankle=T(P);shape=T(mount);J=T(jac);u0=T(U);x0=T(X);target=T(curve)
        local_ids=ii-ids[0];ww=T(gain[:,None]);heel=T(G[:,side,3:,2].min(1))
        lowest=T(np.minimum(G[:,side,3:,2].min(1),skin0[:,:,2].min(1))).clamp_min(.0001)
        full=1. if directed else .72
        src_w=np.ones(len(curve));src_w[anchors-ii[0]]=1.8
        def evaluate():
            r=base@axis_angle_to_matrix(d*ww);a=ankle+dp*ww
            rel=mv(r[:,None],shape)
            if not directed:
                # With a dragging boot viewed almost end-on, leather can reach
                # the ice before the blade. Preserve the lowest rigid material
                # instead of fixing the height of the hidden runner midpoint.
                z=a[:,2]+ww[:,0]*(lowest-(a[:,2]+rel[:,3:,2].amin(1)))
                a=torch.cat((a[:,:2],z[:,None]),1)
            xyz=a[:,None]+rel;uv=u0+mv(J,xyz-x0)
            return a,r,xyz,uv
        for it in range(360):
            a,r,xyz,uv=evaluate();ends=uv[local_ids][:,[3,5]]
            need=ends-target
            if not directed:
                flip=(need.square().sum((1,2))>(ends-target.flip(1)).square().sum((1,2)))
                need=ends-torch.where(flip[:,None,None],target.flip(1),target)
            source=(torch.sqrt(1+(need/2.9).square().sum(2))-1).mean(1)
            obs=(T(src_w)*source).mean()
            step=r[:-1].transpose(-1,-2)@r[1:]
            smooth=.58*((step[1:]-step[:-1])/.045).square().mean()+.50*(torch.diff(a,n=2,dim=0)/.005).square().mean()
            smooth+=.15*((step-torch.eye(3,device='cuda'))/.14).square().mean()
            # Match the height of the filmed supporting point and preserve the
            # soft inside-ice bound for both the runner and the leather shell.
            low=xyz[:,3:6,2].amin(1);skin=xyz[:,6:,2].amin(1);ground=((.045-heel)/.035).clamp(0,1)
            ice=(ground*((low-heel)/(.0015 if directed else .022)).square()).mean()+1.2*(torch.relu(-.0008-skin)/.0017).square().mean()
            prior=.22*(dp/.055).square().mean()+.072*(d/.38).square().mean()
            cost=(full if directed else 3.8)*obs+smooth+ice+prior
            opt.zero_grad(set_to_none=True);cost.backward();opt.step()
            if it==170:
                now=xyz.detach().cpu().numpy();uu,jj=cam.with_jacobian(now/scale,ids)
                u0=T(uu);J=T(jj/scale);x0=T(now)
            if it==250:
                for g in opt.param_groups:g['lr']=.0016
        with torch.no_grad():a,r,xyz,_=evaluate()
        newa=a.cpu().numpy();newr=r.cpu().numpy()
        # Reconstruct both rigid leg chains. Their change of mass must not
        # translate the photographed support foot or the athlete's upper body.
        desired=J0[:,[7,8]].copy();desired[:,side]=newa
        orientation=R0[:,[7,8]].copy();orientation[:,side]=newr
        source=allrot[ids].copy();pelvis=root[ids].copy();com=orig['com']
        for _ in range(8):
            local=source.copy()
            for k in (0,1):place_leg(p,pelvis,local,k,desired[:,k],orientation[:,k],J0[:,4+k])
            _,_,_,actual=evaluate_fk(pelvis,local,p,p['mount_local_m']);pelvis+=com-actual
        _,_,actual_gear,actual=evaluate_fk(pelvis,local,p,p['mount_local_m'])
        pelvis+=com-actual
        root[ids]=pelvis;allrot[ids]=local
        target_uv=cam.project(xyz.detach().cpu().numpy()[local_ids][:,[3,5]]/scale,ii)
        realized=cam.project(actual_gear[local_ids,side][:,[3,5]]/scale,ii)
        stats.append(dict(action=action,source_s=sec[[0,-1]].tolist(),native_anchors=len(anchors),guided_exposures=len(ii),
            cost=float(cost.detach()),target_gap_px=np.percentile(np.linalg.norm(target_uv-curve,axis=-1).mean(1),[50,95,100]).tolist(),
            reach_gap_px=np.percentile(np.linalg.norm(realized-target_uv,axis=-1).mean(1),[50,95,100]).tolist()))
    q=make_quat(allrot);ix=np.searchsorted(pts,p['contact_curve_pts'][0]);q*=np.where((q[ix]*p['local_quaternion'][ix]).sum(-1)<0,-1,1)[None,:,None]
    p.update(local_quaternion=q,pelvis_world_m=root)
    if additional:
        from .programme_mass_height import synchronize_native_root
        p['local_quaternion'][~occupied]=model.packet['local_quaternion'][~occupied]
        synchronize_native_root(p)
        p['pelvis_world_m'][~occupied]=model.packet['pelvis_world_m'][~occupied]
        p.update(mid_blade_reads_sha256=_sha256(reads),mid_blade_trace_sha256=_sha256(traced_file))
    else:
        p.update(continuous_rocker_reads_sha256=_sha256(reads),source_rocker_trace_sha256=_sha256(traced_file))
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'rigid_boot_through_photographed_turns',path=str(dest),parent=_sha256(path),windows=stats)
    return dest

