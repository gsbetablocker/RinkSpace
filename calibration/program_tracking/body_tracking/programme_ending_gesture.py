"""Fit a filmed settling gesture onto two planted blades and one final rigid pose."""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from .action_clip_input import _sha256
from .programme_film_articulation import face_points,facial_material
from .programme_held_pose import ease,finish_anchor,place_leg,blend_rotation
from .programme_photo_motion import BODY_IDS
from .programme_seed import write_packet,log
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk


def fit(reg,out,path,original,reads,evidence,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def mv(r,v):return (r@v[...,None])[...,0]
    def robust(v,s):return torch.sqrt(1+(v/s).square().sum(-1))-1
    def average(x,w):return (x*w).sum()/w.sum().clamp_min(1)
    rec,pts,_,cam=calibration(reg);doc=json.loads(reads.read_text(encoding='utf8'));end=doc['finish']
    m=ProgrammeMotion(path);base_model=ProgrammeMotion(original);p=dict(m.packet);t=m.times
    if doc['source_sha256']!=rec['source']['sha256'] or doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Different finishing footage')
    np.testing.assert_array_equal(pts,p['pts'])
    indices=np.flatnonzero(t>=end['feet_entry_s']-.22);sec=t[indices];first=indices[0]
    hold=np.searchsorted(pts[indices],round(end['hold_s']*p['time_base'][1]/p['time_base'][0]))
    sel=np.minimum(np.arange(len(sec)),hold)
    state=m(sec);local=quat_matrices(p['local_quaternion'][indices]);parents=p['parents'][:22];rest=p['rest']
    face=face_points(state,p,facial_material(p))
    offset=np.einsum('nji,nkj->nki',state['rotations'][:,15],face-state['joints'][:,15,None])
    finger=np.array([25,28,31,34,37,40,43,46,49,52]);wrist=np.repeat([20,21],5)
    hands=np.einsum('nbji,nbj->nbi',state['rotations'][:,wrist],state['joints'][:,finger]-state['joints'][:,wrist])
    _,_,feet=finish_anchor(base_model,cam,doc,evidence)
    ankles=np.array([x[0] for x in feet]);orientation=np.array([x[1] for x in feet])
    target=ankles[:,None]+np.einsum('fij,fkj->fki',orientation,p['mount_local_m'])
    shape=T(p['mount_local_m']);anchor=T(target)
    with np.load(evidence) as z:photo=z['photo'][indices]
    raw=photo[:,np.r_[np.arange(5,17),np.arange(5),[96,100,108,104,92,117,121,129,125,113]]]
    conf=T(np.nan_to_num(np.clip((raw[:,:,2]-1.1)/1.8,0,1)));image=T(np.nan_to_num(raw[:,:,:2]))
    face_offset=T(offset);hand_offset=T(hands)
    root0=T(state['joints'][:hold+1,0]);rot0=T(local[:hold+1,:22]);rest=T(rest)
    par=torch.nn.Parameter(T(np.zeros((hold+1,22,3))));root_move=torch.nn.Parameter(T(np.zeros((hold+1,3))))
    index=torch.as_tensor(sel,device='cuda');gain=T(ease((sec[:hold+1]-sec[0])/.22))
    prior=state['joints'][:,:22];x0=np.concatenate((prior[:,BODY_IDS],face[:,:5],state['joints'][:,finger],state['skates'].reshape(len(sec),12,3)),axis=1)
    scale=cam.info['metres_per_scene_unit'];uv0,J=cam.with_jacobian(x0/scale,indices);uv0=T(uv0);J=T(J/scale);x0=T(x0)
    wgt=T(ease((sec-end['feet_entry_s'])/(end['feet_from_s']-end['feet_entry_s'])))
    hold_label=T((sec>=end['hold_s']-1e-7)*1.)
    floor0=T(state['skates'][:,:,:,2][:,:,3:].min(2));mass=p['mass_ids'];mass_w=T(p['mass_fraction']);mass_off=T(p['mass_offsets'])
    readings=[r for r in doc['finish_feet'] if r['role']=='fit'];fr=np.searchsorted(pts[indices],[r['pts'] for r in readings]);rr=T([[r['left'],r['right']] for r in readings])
    # Smooth the free control variables before composing rotations. A single
    # parameter row is shared by every exposure after the arm reaches its hold.
    def smooth(v):
        a=torch.cat((v[:1].expand_as(v[:2]),v,v[-1:].expand_as(v[:2])))
        return (a[:-4]+4*a[1:-3]+6*a[2:-2]+4*a[3:-1]+a[4:])/16
    def evaluate():
        loc=(rot0@axis_angle_to_matrix(smooth(par)*gain[:,None,None]))[index]
        hip=(root0+smooth(root_move)*gain[:,None])[index]
        pos=[hip];rot=[loc[:,0]]
        for k in range(1,22):
            parent=parents[k];pos.append(pos[parent]+mv(rot[parent],rest[k]-rest[parent]));rot.append(rot[parent]@loc[:,k])
        j=torch.stack(pos,1);r=torch.stack(rot,1);g=j[:,[7,8],None]+mv(r[:,[7,8],None],shape)
        ff=j[:,15,None]+mv(r[:,15,None],face_offset);hands=j[:,wrist]+mv(r[:,wrist],hand_offset)
        xyz=torch.cat((j[:,BODY_IDS],ff[:,:5],hands,g.flatten(1,2)),1)
        uv=uv0+mv(J,xyz-x0)
        centre=((j[:,mass]+mv(r[:,mass],mass_off))*mass_w[None,:,None]).sum(1)
        return loc,j,r,g,uv,centre,xyz
    opt=torch.optim.Adam([par,root_move],lr=.008)
    for it in range(520):
        loc,j,r,g,uv,centre,xyz=evaluate();B=uv[:,:27]
        photo_cost=average(robust(B-image,4.),conf)
        wrist_w=conf[:,[4,5]];wr=uv[:,[4,5]]
        photo_cost+=1.8*average(robust(wr-image[:,[4,5]],4.),wrist_w)
        # Actual optical path of both wrists, including the arm which stays down.
        photo_cost+=.9*average(robust(torch.diff(wr,dim=0)-torch.diff(image[:,[4,5]],dim=0),3.2),torch.minimum(wrist_w[1:],wrist_w[:-1]))
        ends=uv[:,27:].reshape(-1,2,6,2)[fr][:,:,[3,5]]
        photo_cost+=.56*robust(ends-rr,4.).mean()
        feet_cost=average(((g-anchor)/.008).square().sum(-1).mean((1,2)),wgt)
        dz=g[:,:,3:,2].amin(2);feet_cost+=.5*(torch.relu(-.001-dz)/.0025).square().mean()
        reach=torch.linalg.vector_norm(j[:,[1,2]]-T(ankles),dim=2)
        max_len=np.linalg.norm(p['rest'][[1,2]]-p['rest'][[4,5]],axis=1)+np.linalg.norm(p['rest'][[7,8]]-p['rest'][[4,5]],axis=1)
        feet_cost+=average((torch.relu(reach-T(max_len-.0015))/.002).square().mean(1),wgt)
        rel=loc[:-1].transpose(-1,-2)@loc[1:]
        angle=(rel[1:]-rel[:-1]).square().sum((-1,-2));smooth_cost=(angle/.029**2).mean()
        acc=torch.diff(j,n=2,dim=0)/.0004
        smooth_cost+=.45*(torch.sqrt(1+(acc/6.0).square().sum(2))-1).mean()
        acc=torch.diff(centre,n=2,dim=0)/.0004
        smooth_cost+=.44*(acc/6.).square().mean()+.58*(torch.relu(-7.-acc[:,2])/2.4).square().mean()
        loss=photo_cost+.66*feet_cost+smooth_cost+.10*(par/.24).square().mean()+.10*(root_move/.08).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if it in (119,299):
            # Recenter the calibrated projection around the current world pose.
            now=xyz.detach().cpu().numpy();u,d=cam.with_jacobian(now/scale,indices)
            uv0=T(u);J=T(d/scale);x0=T(now)
        if it==360:
            for grp in opt.param_groups:grp['lr']=.0025
        if it in (0,119,299,519):
            log(out,'ending_gesture_image_and_rink_contacts',version=version,iteration=it,loss=float(loss.detach()),
                photo=float(photo_cost.detach()),feet=float(feet_cost.detach()),motion=float(smooth_cost.detach()))
    with torch.no_grad():loc,j,r,g,*_=evaluate()
    root=p['pelvis_world_m'].copy();root[indices]=j[:,0].cpu().numpy()
    allrot=quat_matrices(p['local_quaternion']);allrot[indices,:22]=loc.cpu().numpy()
    # Enforce reach on each leg and finish the contact exactly with two-link IK.
    # The optimization already included both endpoints, length, and ice residuals.
    J=j.cpu().numpy();R=r.cpu().numpy();w=wgt.cpu().numpy()[:,None]
    poses=allrot[indices].copy()
    for k in (0,1):
        gap=J[:,1+k]-ankles[k];maximum=max_len[k]-.00025
        zlimit=np.sqrt(np.maximum(maximum**2-(gap[:,:2]**2).sum(1),.005))
        root[indices,2]-=w[:,0]*np.maximum(0,gap[:,2]+(root[indices,2]-J[:,0,2])-zlimit)
    for k in (0,1):
        ankle=J[:,7+k]+w*(ankles[k]-J[:,7+k])
        rot=blend_rotation(R[:,7+k],orientation[k],w)
        place_leg(p,root[indices],poses,k,ankle,rot,J[:,4+k])
    allrot[indices]=poses;allrot[indices[hold:]]=allrot[indices[hold]];root[indices[hold:]]=root[indices[hold]]
    q=make_quat(allrot);q*=np.where((q[first]*p['local_quaternion'][first]).sum(-1)<0,-1,1)[None,:,None]
    p.update(pelvis_world_m=root,local_quaternion=q,ending_gesture_reads_sha256=_sha256(reads),
             fixed_pose_from_pts=pts[indices[hold]])
    _,_,_,com=evaluate_fk(root[indices],allrot[indices],p,p['mount_local_m'])
    pos=p['mass_plane_position_m'].copy();speed=p['mass_plane_velocity_m_s'].copy()
    pos[indices]=com[:,:2]
    s=CubicSpline(sec[:hold+1],pos[indices[:hold+1]],bc_type=((1,speed[first]),(1,np.zeros(2))))
    speed[indices[:hold+1]]=s(sec[:hold+1],1);speed[indices[hold:]]=0
    p['mass_plane_position_m']=pos;p['mass_plane_velocity_m_s']=speed
    for key in ('pelvis_velocity_offset_m_s','pelvis_midpoint_offset_m','pelvis_quarter_offset_m'):
        a=p[key].copy();weight=1-ease((t[:len(a)]-sec[0])/.20);a*=weight.reshape((-1,)+(1,)*(a.ndim-1));p[key]=a
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    return dest

