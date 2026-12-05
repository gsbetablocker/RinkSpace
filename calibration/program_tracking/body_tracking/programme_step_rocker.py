"""Resolve an extended leg's bending plane and rocker from a filmed glide."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp
from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, quat_matrices, make_quat


def fit(reg,out,path,pose_path,lines_path,shot,side,window,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    def err(x,s):return torch.sqrt(1+(x/s).square().sum(-1))-1
    doc,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    np.testing.assert_array_equal(p['pts'],pts)
    source=doc['source']['sha256']
    if str(p['source_sha256'])!=source or str(p['camera_sha256'])!=doc['camera']['sha256']:raise ValueError('Step reference mismatch')
    a,b=window;t=fn.times;ix=np.flatnonzero((t>=a-.22)&(t<=b+.22))
    f=('left','right').index(side);hip,knee,ankle=1+f,4+f,7+f
    for file in (pose_path,lines_path):
        with np.load(file) as z:
            np.testing.assert_array_equal(z['pts'],pts)
            if str(z['source_sha256'])!=source:raise ValueError('Step on different film')
    if not np.all(cam.shot_ids[ix]==shot):raise ValueError('Step crosses cut')
    with np.load(pose_path) as z:obs=z['whole'][ix].copy()
    with np.load(lines_path) as z:lines=T(z['curve'][ix,f]);lw=T(z['quality'][ix,f])
    with np.load(path.with_suffix('')/(shot+'.npz')) as z:
        i=np.searchsorted(z['pts'],pts[ix]);np.testing.assert_array_equal(z['pts'][i],pts[ix])
        uv=T(np.concatenate((z['joint55_uv'][i][:,[knee,ankle]],z['skate6_uv'][i,f]),1))
    root=p['pelvis_world_m'];mat=quat_matrices(p['local_quaternion'])
    joints,R,g,_=evaluate_fk(root[ix],mat[ix],p,p['mount_local_m'])
    xyz=np.concatenate((joints[:,[knee,ankle]],g[:,f]),1);old=T(xyz)
    sc=cam.info['metres_per_scene_unit'];_,jac=cam.with_jacobian(xyz/sc,ix);J=T(jac/sc)
    row=T(cam.readout_times(ix))[:,None]*(uv[:,:,1]/1079-.5).clamp(-.5,.5)
    n=len(ix);local_time=t[ix];u=np.arange(n)/3.;B=BSpline.design_matrix(u,np.arange(-3,int(np.floor(u[-1]))+5),3).toarray()
    weight=T(B);hinge=T([1.,0.,0.])
    def seed(bone):
        # The straightened limb loses its axial angle in the central image.
        # Use the two photographed approaches to select the shorter angular path.
        times=[local_time[0],local_time[-1]]
        return T(Slerp(times,Rotation.from_matrix(R[[0,-1],bone]))(local_time).as_matrix())
    thigh0,foot0=seed(hip),seed(ankle)
    rest=p['rest'];h0=T(joints[:,hip]);femur=T(rest[knee]-rest[hip]);tibia=T(rest[ankle]-rest[knee])
    mount=T(p['mount_local_m'][f]);hip_base=T(R[:,0]).transpose(1,2)
    source_foot=obs[:,17+3*f:20+3*f]
    target=T(np.stack((obs[:,13+f],obs[:,15+f],source_foot[:,:2].mean(1),source_foot[:,2]),1))
    corr=torch.nn.Parameter(T(np.zeros((B.shape[1],7))))
    opt=torch.optim.Adam([corr],lr=.026)
    bend=np.arctan2(mat[ix,knee,2,1],mat[ix,knee,1,1]);theta0=T(np.interp(local_time,[local_time[0],local_time[-1]],bend[[0,-1]].clip(.03,2.7)))
    for epoch in range(370):
        d=weight@corr
        th=thigh0@axis_angle_to_matrix(d[:,:3]);theta=(theta0+d[:,3]).clamp(.009,2.8)
        kr=axis_angle_to_matrix(theta[:,None]*hinge);shin=th@kr
        foot=foot0@axis_angle_to_matrix(d[:,4:])
        k=h0+(th@femur);an=k+(shin@tibia)
        gear=an[:,None]+(foot[:,None]@mount[:,:,None]).squeeze(-1)
        loc=torch.stack((hip_base@th,kr,shin.transpose(1,2)@foot),1)
        pts3=torch.cat((k[:,None],an[:,None],gear),1);mv=pts3-old
        im=uv+(J@(mv+row[:,:,None]*torch.gradient(mv,spacing=.02,dim=0)[0])[...,None]).squeeze(-1)
        loss=2.0*(target[:,:,2].square()*err(im[:,[0,1,3,4]]-target[:,:,:2],3.4)).mean()
        rail=im[:,5:8];seg=rail[:,1:]-rail[:,:2];delta=lines[:,:,None]-rail[:,None,:2]
        frac=((delta*seg[:,None]).sum(-1)/seg.square().sum(-1)[:,None].clamp_min(.01)).clamp(0,1)
        dist=(delta-frac[...,None]*seg[:,None]).square().sum(-1).amin(-1)
        loss+=3.6*(lw[:,None]*(torch.sqrt(1+dist/2.8**2)-1)).mean()
        loss+=.85*err(im[:,1:]-uv[:,1:],4.5).mean()+.75*err(mv[:,1:],.048).mean()
        loss+=.47*err(im[:,:1]-uv[:,:1],5.).mean()+.22*d.square().mean()
        step=loc[:-1].transpose(-1,-2)@loc[1:]
        loss+=.95*torch.diff(step,dim=0).square().sum((-1,-2)).mean()/.028**2
        loss+=.46*(step-torch.eye(3,device='cuda')).square().sum((-1,-2)).mean()/.075**2
        loss+=.55*torch.diff(pts3,n=2,dim=0).square().sum(-1).mean()/.008**2
        opt.zero_grad();loss.backward();opt.step()
        if epoch in (160,250,320):opt.param_groups[0]['lr']*=.45
    if not torch.isfinite(loss):raise ValueError('Nonfinite step')
    ids=[hip,knee,ankle];blend=ease(np.minimum(local_time-local_time[0],local_time[-1]-local_time)/.19)
    orig=mat[np.ix_(ix,ids)];change=Rotation.from_matrix((orig.swapaxes(-1,-2)@loc.detach().cpu().numpy()).reshape(-1,3,3)).as_rotvec().reshape(n,3,3)
    mat[np.ix_(ix,ids)]=orig@Rotation.from_rotvec((change*blend[:,None,None]).reshape(-1,3)).as_matrix().reshape(n,3,3,3)
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=make_quat(mat),step_rocker_parent_sha256=_sha256(path),step_rocker_pose_sha256=_sha256(pose_path),
                             step_rocker_lines_sha256=_sha256(lines_path)))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(path.parent/(version+'_phase.npz'),**dict(z))
    log(out,'filmed_step_rocker',range=[a,b],shot=shot,side=side,path=str(dest),sha256=_sha256(dest))
    return dest
