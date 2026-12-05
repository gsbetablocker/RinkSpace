"""Fit the two rigid skate poses during a kneel and the athlete's shared finishing pose."""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_ik import swing
from .programme_world_motion import ProgrammeMotion, evaluate_fk, quat_matrices, make_quat
from .programme_world_player import equipment


def ease(x):
    x=np.clip(x,0.,1.)
    return x**3*(10+x*(6*x-15))


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-12)


def blend_rotation(a,b,weight):
    a,b=np.broadcast_arrays(a,b)
    relative=a.swapaxes(-1,-2)@b
    rv=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(*relative.shape[:-2],3)
    return a @ Rotation.from_rotvec((rv*weight).reshape(-1,3)).as_matrix().reshape(relative.shape)


def place_leg(packet,root,local,foot,ankle,rotation,knee):
    """Analytic two-link IK. Preserve twist and the body's actual two bone lengths."""
    place_chain(packet,root,local,(1+foot,4+foot,7+foot),ankle,rotation,knee)


def place_chain(packet,root,local,bones,target,rotation,bend_hint):
    """Place a hand or foot with its world orientation and the original two bone lengths."""
    joints,world,_,_=evaluate_fk(root,local,packet,packet['mount_local_m'])
    hip,kne,ank=bones
    H=joints[:,hip];d=target-H;axis=unit(d)
    a=np.linalg.norm(packet['rest'][hip]-packet['rest'][kne])
    b=np.linalg.norm(packet['rest'][kne]-packet['rest'][ank])
    length=np.clip(np.linalg.norm(d,axis=1),abs(a-b)+1.e-7,a+b-1.e-7)
    x=(a*a-b*b+length**2)/(2*length)
    orth=bend_hint-H;orth-=axis*(orth*axis).sum(1,keepdims=True)
    K=H+x[:,None]*axis+np.sqrt(np.maximum(0,a*a-x*x))[:,None]*unit(orth)
    upper=swing(joints[:,kne]-H,K-H)@world[:,hip]
    lower=swing(joints[:,ank]-joints[:,kne],H+length[:,None]*axis-K)@world[:,kne]
    local[:,hip]=world[:,packet['parents'][hip]].swapaxes(-1,-2)@upper
    local[:,kne]=upper.swapaxes(-1,-2)@lower
    local[:,ank]=lower.swapaxes(-1,-2)@rotation


def anchors(camera,motion,held,kneeling):
    sec=motion.times;packet=motion.packet;scale=camera.info['metres_per_scene_unit']
    until=held['opening']['both_until_s'];tb=float(packet['time_base'][0])/packet['time_base'][1]
    ids=np.flatnonzero(sec<=until);s=motion(sec[ids]);shell=equipment(packet)[:,:14]
    targets=[]
    for foot in (0,1):
        material=packet['mount_local_m'][foot]
        anchor=np.median(s['joints'][:,7+foot],axis=0)
        base=Rotation.from_matrix(s['rotations'][:,7+foot]).mean().as_matrix()
        records=[(r['pts'],r['uv']) for r in held['feet'] if r['material']==('outer_steel','rear_right')[foot] and r['role']=='fit']
        if foot==0:
            records.extend((r['pts'],r['visible_rail_uv']) for r in kneeling['samples']
                           if r['role']=='fit' and r['pts']*tb<=until and len(r['visible_rail_uv'])==2)
        ix=np.searchsorted(packet['pts'],[r[0] for r in records]);pixels=np.array([r[1] for r in records])
        shape=np.r_[material[3:],shell[foot]]
        def placement(x):
            r=Rotation.from_rotvec(x[2:]).as_matrix()@base
            points=shape@r.T
            centre=np.r_[x[:2],.001-points[:,2].min()]
            return centre,r
        def errors(x):
            centre,r=placement(x)
            ends=centre+material[[3,5]]@r.T
            uv=camera.project(np.broadcast_to(ends,(len(ix),2,3))/scale,ix)
            knee=np.median(s['joints'][:,4+foot],axis=0)
            shin=np.linalg.norm(packet['rest'][7+foot]-packet['rest'][4+foot])
            separation=[] if not targets else [max(0.,.135-np.linalg.norm(centre-targets[0][0]))/.006]
            return np.r_[(uv-pixels).ravel()/4,(x[:2]-anchor[:2])/.065,x[2:]/.34,
                         (np.linalg.norm(centre-knee)-shin)/.014,separation]
        solved=least_squares(errors,np.r_[anchor[:2],0,0,0],loss='soft_l1')
        targets.append(placement(solved.x))
    return targets


def finish_anchor(motion,camera,held,evidence):
    p=motion.packet;t=motion.times;sec=held['finish'];ii=np.flatnonzero(t>=sec['hold_s']-1e-7)
    q=p['local_quaternion'][ii];same=np.where((q*q[len(ii)//2]).sum(-1,keepdims=True)<0,-q,q)
    mean=quat_matrices(unit(same.mean(0,keepdims=True)))
    centre=np.median(motion.xyz(t[ii]),axis=0)
    joints,R,gear,_=evaluate_fk(centre[None],mean,p,p['mount_local_m'])
    rows=[r for r in held['finish_feet'] if r['role']=='fit' and r['pts']>=p['pts'][ii[0]]]
    samples=np.searchsorted(p['pts'],[r['pts'] for r in rows])
    scale=camera.info['metres_per_scene_unit'];feet=[]
    for side,label in enumerate(('left','right')):
        shape=p['mount_local_m'][side];ref=R[0,7+side];rail=ref@(shape[5]-shape[3])
        horizontal=rail.copy();horizontal[2]=0
        level=swing(rail[None],horizontal[None])[0]@ref
        marks=np.asarray([r[label] for r in rows])
        def skate(x):
            orientation=Rotation.from_rotvec([0,0,x[2]]).as_matrix()@level
            local=shape@orientation.T
            return np.r_[x[:2],.0006-local[3:,2].min()],orientation
        def ends(x):
            anchor,rot=skate(x);world=anchor+shape[[3,5]]@rot.T
            uv=camera.project(np.broadcast_to(world/scale,(len(samples),2,3)),samples)
            return np.r_[(uv-marks).ravel()/4,x[2]/.6]
        x=least_squares(ends,np.r_[joints[0,7+side,:2],0.],loss='soft_l1').x
        feet.append(skate(x))
    foot_anchor=np.stack([row[0] for row in feet])
    centre+=np.mean(foot_anchor-joints[0,[7,8]],axis=0)
    # A fixed point in the rink still moves in the zooming and panning image.
    # Use all terminal exposures to estimate the reference translation.
    with np.load(evidence) as z:photo=z['photo'][ii]
    nodes=np.array([16,17,18,19,20,21,1,2,4,5,7,8])
    # The lowered arm can exchange depth with the torso in a per-frame prior.
    # Fit one set of joint rotations to every exposure of the held gesture.
    bones=np.array([1,2,3,4,5,6,9,12,13,14,15,16,17,18,19,20,21])
    fingers=np.array([25,28,31,34,37,40,43,46,49,52])
    body_nodes=np.r_[nodes,fingers]
    raw=photo[:,np.r_[np.arange(5,17),[96,100,108,104,92,117,121,129,125,113]]]
    good=(raw[:,:,2]>1.55)&np.isfinite(raw).all(-1)
    from .programme_film_articulation import face_points,facial_material
    mtl=facial_material(p)
    ff=face_points(dict(joints=joints,rotations=R),p,mtl)
    face_off=(ff[0,:5]-joints[0,15])@R[0,15]
    def arm_state(x):
        loc=mean.copy()
        loc[0,bones]=mean[0,bones]@Rotation.from_rotvec(x[3:].reshape(-1,3)).as_matrix()
        j,r,_,_=evaluate_fk((centre+x[:3])[None],loc,p,p['mount_local_m'])
        return j[0],loc,j[0,15]+face_off@r[0,15].T
    def arm_errors(x):
        j,_,face=arm_state(x)
        pts=np.broadcast_to(j[body_nodes]/scale,(len(ii),len(body_nodes),3))
        face_uv=camera.project(np.broadcast_to(face/scale,(len(ii),5,3)),ii)
        fg=photo[:,:5,2]>1.8
        return np.r_[(camera.project(pts,ii)-raw[:,:,:2])[good].ravel()/(5*np.sqrt(len(ii))),
                     (face_uv-photo[:,:5,:2])[fg].ravel()/(5*np.sqrt(len(ii))),
                     (j[[7,8]]-foot_anchor).ravel()/.009,x[3:]/.36,x[:3]/.08]
    fitted=least_squares(arm_errors,np.zeros(3+3*len(bones)),loss='soft_l1',max_nfev=55)
    _,mean,_=arm_state(fitted.x);centre+=fitted.x[:3]
    # Both soles are planted. Solve the legs to the two level blades at their
    # individual heights, keeping the photo-derived pelvis and arm pose.
    j,R,gear,_=evaluate_fk(centre[None],mean,p,p['mount_local_m'])
    for side in (0,1):
        ankle,rot=feet[side]
        place_leg(p,centre[None],mean,side,ankle[None],rot[None],j[:,4+side])
    return centre,mean[0],feet


def planted_shins(p,root,local,state,clock,opening,targets):
    """Fit the knees on their skinned surfaces while the two ankles are planted."""
    from .programme_ice_brush import materials,surface
    mtl=[]
    for k in (0,1):
        shape,weight,dirs,offset,_=materials(p,k,k)
        mtl.append((shape[offset:],weight[offset:],dirs[:,3*offset:],0,[]))
    s=state['joints'];base=root.copy();original=local.copy()
    anchor=[];orient=[];weights=[];height=[]
    for k in (0,1):
        until=(opening['both_until_s'],opening['right_until_s'])[k]
        release=(opening['left_release_s'],opening['right_release_s'])[k]
        a=(1-ease((clock-until)/(release-until)))[:,None]
        anchor.append((1-a)*s[:,7+k]+a*targets[k][0])
        orient.append(blend_rotation(state['rotations'][:,7+k],targets[k][1],a))
        material=np.r_[equipment(p)[k,:14],p['mount_local_m'][k,3:]]
        low=anchor[k][:,2]+np.einsum('ij,kj->ik',orient[k][:,2],material).min(1)
        anchor[k][:,2]+=np.maximum(.0006-low,0)*np.minimum(a[:,0]*20,1)
        weights.append(a);height.append(gaussian_filter1d(s[:,4+k,2],2.4,mode='nearest'))
    reference_skin={k:surface(dict(state,joints=state.get('original_joints',s)),p,mtl[k])[:,:,2].min(1) for k in (0,1)}
    for _ in range(6):
        target=[]
        for k in (0,1):
            fixed=np.median(s[clock<=opening['both_until_s'],4+k],axis=0)
            desired=s[:,4+k]+weights[k]*(fixed-s[:,4+k])
            dz=height[k]-anchor[k][:,2]
            length=np.linalg.norm(p['rest'][4+k]-p['rest'][7+k])
            dz=np.clip(dz,-length+.00001,length-.00001)
            radial=unit(desired[:,:2]-anchor[k][:,:2])*np.sqrt(length**2-dz**2)[:,None]
            target.append(anchor[k]+np.c_[radial,dz])
        off=s[:,1:3]-s[:,:1];target=np.stack(target,1)
        lengths=np.linalg.norm(p['rest'][[1,2]]-p['rest'][[4,5]],axis=1)
        w=np.stack(weights,1)**2
        for _ in range(6):
            vec=root[:,None]+off-target;u=unit(vec);gap=np.linalg.norm(vec,axis=2)-lengths
            matrix=u.swapaxes(1,2)@(w*u)+.008*np.eye(3)
            rhs=(u.swapaxes(1,2)@(w*gap[:,:,None]))[:,:,0]+.008*(root-base)
            root-=np.linalg.solve(matrix,rhs[:,:,None])[:,:,0]
        local[:]=original
        for k in (0,1):
            place_leg(p,root,local,k,anchor[k],orient[k],target[:,k])
        j,r,_,_=evaluate_fk(root,local,p,p['mount_local_m'])
        for k in (0,1):
            skin=surface(dict(joints=j,rotations=r),p,mtl[k])[:,:,2].min(1)
            weight=weights[k][:,0]
            desired=np.maximum(.0004,gaussian_filter1d(reference_skin[k],2.4,mode='nearest'))
            height[k]+=np.clip(desired-skin,-.035,.035)*weight
            height[k]+=weight*(gaussian_filter1d(height[k],1.6,mode='nearest')-height[k])
    return root,local


def fit(reg,out,path,reads,knee_reads,evidence,version):
    record,pts,_,cam=calibration(reg);m=ProgrammeMotion(path);p=dict(m.packet);t=m.times
    doc=json.loads(reads.read_text(encoding='utf8'));kneeling=json.loads(knee_reads.read_text(encoding='utf8'))
    for source in (doc,kneeling):
        if source['source_sha256']!=record['source']['sha256']:raise ValueError('Different source for static pose')
    np.testing.assert_array_equal(p['pts'],pts)
    if str(p['camera_sha256'])!=record['camera']['sha256']:raise ValueError('Different rink camera')
    targets=anchors(cam,m,doc,kneeling)
    local=quat_matrices(p['local_quaternion']);root=p['pelvis_world_m'].copy();opening=doc['opening'];finish=doc['finish']
    use=np.flatnonzero(t<opening['right_release_s']+.04);state=m(t[use])
    source_local=local[use].copy()
    # In the held phases the noisy monocular prior cannot determine rapid
    # depth changes. Retain the filmed change of pose on the longer time scale.
    q0=p['local_quaternion'];smooth=gaussian_filter1d(q0,3.6,axis=0,mode='nearest')
    rs=quat_matrices(unit(smooth));r0=gaussian_filter1d(root,3.8,axis=0,mode='nearest')
    blend_start=opening['right_until_s']-.08
    blend_duration=opening['right_release_s']-.02-blend_start
    mix=1-ease((t[use]-blend_start)/blend_duration)
    root[use]+=mix[:,None]*(r0[use]-root[use])
    loc=blend_rotation(source_local,rs[use],mix[:,None,None])
    # The target ankle positions on release still come directly from the
    # original skater. The root-to-hip vectors follow the damped root rotation.
    j,_,_,_=evaluate_fk(root[use],loc,p,p['mount_local_m'])
    state=dict(state,original_joints=state['joints'],joints=state['joints'].copy())
    state['joints'][:,:3]=j[:,:3]
    root[use],local[use]=planted_shins(p,root[use],loc,state,t[use],opening,targets)
    fixed,pose,feet=finish_anchor(m,cam,doc,evidence)
    tail=np.flatnonzero(t>=finish['feet_entry_s']);a=ease((t[tail]-finish['entry_s'])/(finish['hold_s']-finish['entry_s']))
    pre=ease((t[tail]-finish['entry_s'])/.18)
    root[tail]+=pre[:,None]*(r0[tail]-root[tail])
    local[tail]=blend_rotation(local[tail],rs[tail],pre[:,None,None])
    root[tail]+=a[:,None]*(fixed-root[tail]);local[tail]=blend_rotation(local[tail],np.broadcast_to(pose,local[tail].shape),a[:,None,None])
    weight=ease((t[tail]-finish['feet_entry_s'])/(finish['feet_from_s']-finish['feet_entry_s']))[:,None]
    j,r,_,_=evaluate_fk(root[tail],local[tail],p,p['mount_local_m'])
    fixed_ankles=np.stack([v[0] for v in feet])
    # Once the feet have stopped, do not let monocular depth changes drag the
    # hips and both boots through the rink during the final arm gesture.
    shift=(fixed_ankles-j[:,[7,8]]).mean(1)
    root[tail]+=(1-a[:,None])*weight*shift
    last=local[tail].copy()
    for k in (0,1):
        goal=j[:,7+k]+weight*(feet[k][0]-j[:,7+k])
        frame=blend_rotation(r[:,7+k],feet[k][1],weight)
        place_leg(p,root[tail],last,k,goal,frame,j[:,4+k]+(1-a[:,None])*weight*shift)
    local[tail]=last
    q=make_quat(local)
    # Preserve the original tangent conventions outside the changed intervals.
    p.update(local_quaternion=q,pelvis_world_m=root,held_pose_reads_sha256=_sha256(reads),held_pose_parent_sha256=_sha256(path))
    for key in ('pelvis_velocity_offset_m_s','pelvis_midpoint_offset_m','pelvis_quarter_offset_m'):
        arr=p[key].copy();wt=1-ease((t[:len(arr)]-finish['entry_s'])/(finish['hold_s']-finish['entry_s']))
        wt*=ease((t[:len(arr)]-blend_start)/blend_duration)
        arr*=wt.reshape((-1,)+(1,)*(arr.ndim-1));p[key]=arr
    pos=p['mass_plane_position_m'].copy();speed=p['mass_plane_velocity_m_s'].copy()
    _,_,_,com=evaluate_fk(root,local,p,p['mount_local_m'])
    for indices in (use,tail):
        delta=np.zeros_like(pos);delta[indices]=com[indices,:2]-pos[indices]
        pos+=delta;speed+=np.gradient(delta,t,axis=0,edge_order=2)
        spline=CubicSpline(t[indices],pos[indices],bc_type='natural')
        wt=(1-ease((t[indices]-blend_start)/blend_duration)) if indices[0]==0 else ease((t[indices]-finish['entry_s'])/.18)
        speed[indices]+=wt[:,None]*(spline(t[indices],1)-speed[indices])
    static=t>=finish['hold_s']-1e-7
    speed[static]=0
    p['mass_plane_position_m']=pos;p['mass_plane_velocity_m_s']=speed
    dest=path.with_name(version+'.npz');write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'two_rink_fixed_boots_and_finishing_pose',path=str(dest),reference=_sha256(path),
        source=doc['source_sha256'],ankle_anchors_m=[a.tolist() for a,_ in targets],finish_position_m=fixed.tolist())
    return dest

