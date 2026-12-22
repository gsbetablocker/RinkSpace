"""Recover programme articulation in rotating anatomical frames with fixed skate controls."""
import json
import shutil
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.spatial.transform import Rotation

from body_rotation_refit import degrees, geodesic, unit, transition
from fit_transitions import prepared
from fit_visible_flow import UPPER, hub, lift, seed_frames, wm
from joint_source_objective import LANDMARK, matrix, qexp
from joint_validation import JUMPS
from query_single_motion import ProgrammeMotion
from runner_image_review import WORK, digest, write
from single_motion_hands import HAND
from visual_body_controls import Projection, T, rotate


PARENT = WORK/'body_rotation'
OUT = WORK/'articulation'


def log(event, **fields):
    entry = dict(event=event, time=time.time(), **fields)
    with (OUT/'fit.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(entry)+'\n')
    print(entry, flush=True)


def quats(rotations):
    shape = rotations.shape
    return lift(Rotation.from_matrix(rotations.reshape(-1,3,3)).as_quat().reshape(*shape[:-2],4))


def by_shot(data, shot, smooth):
    result = np.empty_like(data)
    for ids in np.split(np.arange(len(data)),np.flatnonzero(shot[1:]!=shot[:-1])+1):
        result[ids] = smooth(data[ids])
    return result


def ramp_from(mask, hold, width):
    if not mask.any():return np.ones(len(mask))
    u=np.clip((distance_transform_edt(~mask)-hold)/width,0,1)
    return u**3*(10+u*(-15+6*u))


def fit(steps, refinement=False, continuous=False, surface_motion=False, surface_gain=1.):
    OUT.mkdir(exist_ok=True)
    key = digest(PARENT/'candidate.npz')
    log('start', parent=key, iterations=steps)
    motion = ProgrammeMotion(PARENT)
    clock = motion.pts/12800.
    shot = motion.camera.shot_ids
    project = Projection(motion)
    ratio = project.ratio
    n = len(clock)
    par = motion.ref.body.parents
    with np.load(PARENT/'result.npz') as z:
        assert str(z['transfer_parameter_sha256']) == key
        joints = z['native22_world_mid']
        ortho = z['native_body_FK_world_R_mid']
        current = z['local_R_mid'][:,UPPER-1]
        xyz = z['COCO_world_mid']
        palm = z['grasp_palm_world_mid']
        segment = z['grasp_segment_world_mid']
        grip = json.loads(str(z['grasp_relations_json']))['grip_interval']
    with np.load(PARENT/'trajectory.npz') as packet:
        assert np.all(packet['csk_affected']==1)
        old_pole = packet['csk_pole']
    root = ortho[:,0]
    with np.load(WORK/'single_motion/result.npz') as z:
        np.testing.assert_array_equal(z['source_pts'],motion.pts)
        prior = z['local_R_mid'][:,UPPER-1]
        earlier = z['native22_world_mid']
        earlier_root = z['Q_world_mid']
    with np.load(prepared/'input.npz') as z:
        raw_pose=z['pose_axis_angle'].reshape(n,21,3)
    raw_local=Rotation.from_rotvec(raw_pose.reshape(-1,3)).as_matrix().reshape(n,21,3,3)
    bones_np=(motion.ref.body.J-motion.ref.body.J[par])*motion.ref.body.scale*ratio
    def local_shoulder_axis(local):
        frames={0:np.broadcast_to(np.eye(3),(n,3,3))}
        pos={0:np.zeros((n,3))}
        for k in UPPER:
            pos[k]=pos[par[k]]+(frames[par[k]]@bones_np[k])
            frames[k]=frames[par[k]]@local[:,np.flatnonzero(UPPER==k)[0]]
        return unit(pos[16]-pos[17]),frames[9]
    def axis(j, r):
        return (r.swapaxes(-1,-2)@(j[:,16]-j[:,17])[...,None])[...,0]
    disagreement = degrees(axis(joints,root),axis(earlier,earlier_root))
    gain = np.clip((disagreement-28.)/60.,0,1)*.85
    flights = np.logical_or.reduce([(clock>=a-.14)&(clock<=b+.14) for _,a,b in JUMPS])
    gain[flights] = 0
    pose_shot=np.zeros(n,dtype=int) if continuous else shot
    template = by_shot(current,pose_shot,lambda x:seed_frames(x,1.5))
    # Reconnect accumulated trunk twist even in slower gliding turns. A
    # directed 3D axis works for deep backbends and side-on spins as well.
    spine = [0,1,2]
    template[:,spine] = geodesic(template[:,spine],prior[:,spine],gain[:,None,None])
    if refinement:
        reference_axis,reference_chest=local_shoulder_axis(by_shot(prior,pose_shot,lambda x:seed_frames(x,1.3)))
        raw_axis,raw_chest=local_shoulder_axis(by_shot(raw_local[:,UPPER-1],pose_shot,lambda x:seed_frames(x,1.2)))
        agreement3d=np.clip((55.-degrees(reference_axis,raw_axis))/35.,0.,1.)
        initial_axis,initial_chest=local_shoulder_axis(template)
        guide_axis=T(unit(initial_axis*(1.-agreement3d[:,None])+reference_axis*agreement3d[:,None]))
        guide_chest=T(geodesic(initial_chest,reference_chest,(.7*agreement3d)[:,None]))
        angular_limit=T(np.deg2rad([12,12,13,30,20,20,35,64,64,80,80,80,80]))[None,:,None]
        def torso_twist(r):
            return torch.atan2(r[:,0,2]-r[:,2,0],r[:,0,0]+r[:,2,2])
        twist_limit=torch.maximum(torso_twist(T(raw_chest)).abs(),torso_twist(T(reference_chest)).abs())+.10
    grip_mask = (motion.pts>=grip['start_pts']) & (motion.pts<=grip['end_pts'])
    root_rel = root[:,None,None].swapaxes(-1,-2)@ortho[:,[[1,2],[4,5]]]
    leg_guides = by_shot(root_rel,pose_shot,lambda x:seed_frames(x,2.4))
    # The two-bone chain has one positional degree of freedom with the boot
    # and hip fixed. Filter the actual radial knee offset in the pelvis frame.
    hip, knee, ankle = joints[:,1:3],joints[:,4:6],joints[:,7:9]
    axis3 = unit(ankle-hip)
    centre = hip+axis3*((knee-hip)*axis3).sum(-1,keepdims=True)
    radial = knee-centre
    radius = np.linalg.norm(radial,axis=-1,keepdims=True)
    radial_local = (root[:,None].swapaxes(-1,-2)@radial[...,None])[...,0]
    mean = by_shot(radial_local,pose_shot,lambda x:gaussian_filter1d(x,2.,axis=0,mode='nearest'))
    pole = (root[:,None]@mean[...,None])[...,0]
    pole -= axis3*(pole*axis3).sum(-1,keepdims=True)
    pole = unit(np.where(np.linalg.norm(pole,axis=-1,keepdims=True)>1.e-6,pole,old_pole))
    tangent = np.cross(axis3,pole)
    bone = T((motion.ref.body.J-motion.ref.body.J[par])*motion.ref.body.scale*ratio)
    fingers = np.concatenate([motion.nodes(s)[0][:,25:55] for s in np.array_split(clock,96)])*ratio
    anchors = np.r_[LANDMARK[:11],np.repeat([20,21],15)]
    parts = np.r_[np.arange(11),np.arange(17,47),13,14]
    xyz0 = np.concatenate([xyz[:,:11],fingers],axis=1)
    offsets = T((ortho[:,anchors].swapaxes(-1,-2)@(xyz0-joints[:,anchors])[...,None])[...,0])
    wrist_offset = T((ortho[:,20].swapaxes(-1,-2)@(palm-joints[:,20])[...,None])[...,0])
    with np.load(PARENT/'body_projection_review.npz') as z:
        np.testing.assert_array_equal(z['pts'],motion.pts)
        olduv = z['current'][:,parts]
    with np.load(WORK/'visible_programme/wholebody133.npz') as z:
        raw = z['raw'][:,np.r_[np.arange(17),91+HAND,112+HAND]][:,parts]
    with np.load(WORK/'visible_flow/limb_tracks.npz') as z:
        xy = z['xy'][:,parts]
        track_conf = z['confidence'][:,parts]
        accepted = z['accepted'][:,parts]
        flow = z['flow'][:,parts]
        votes = z['votes'][:,parts]
    rawxy = raw[:,:,:2]
    weights = np.r_[np.full(5,.5),[2,2,2.2,2.2,2.4,2.4],np.full(30,.23),[2,2]]
    target = T(np.nan_to_num(xy))
    confidence = T(np.isfinite(xy).all(-1)*accepted*np.clip((track_conf-.7)/2.5,0,1)*weights)
    same = T(shot[1:]==shot[:-1])
    # Isolated swapped detections should not force a limb through the body.
    agreement = np.linalg.norm(xy-rawxy,axis=-1)<22
    goodraw = np.isfinite(rawxy).all(-1)&(raw[:,:,2]>=2)&(agreement|~accepted)
    raw_weight = T(goodraw*weights)
    raw_target = T(np.nan_to_num(rawxy))
    flow_weight = T((votes>=3)*np.isfinite(flow).all(-1)*weights)*same[:,None]
    source_flow = T(np.nan_to_num(flow))
    parent_uv = T(olduv)
    old_error = (parent_uv-raw_target).norm(dim=-1)
    special = np.zeros((n,43))
    for sec,indices in [(47.24,[9]),(125.66,[10]),(138.92,[9,10]),(161.08,[9,10])]:
        special[np.ix_(abs(clock-sec)<.105,indices)] = 1
    protected = T(special)
    manual=parent_uv.clone()
    manual_weight=torch.zeros_like(protected)
    if continuous:
        for sec,j,point in [(47.24,9,[1153,412]),(138.92,9,[1013,327]),(138.92,10,[817,360]),
                            (90.06,9,None),(125.66,10,None)]:
            i=abs(clock-sec).argmin()
            displacement=(T(point) if point is not None else raw_target[i,j])-parent_uv[i,j]
            displacement=displacement*(12./displacement.norm().clamp_min(12.))
            band=np.flatnonzero(abs(clock-sec)<.15)
            strength=T(np.exp(-.5*((clock[band]-sec)/.055)**2))
            manual[band,j]=parent_uv[band,j]+strength[:,None]*displacement
            manual_weight[band,j]=strength
        focus=np.zeros(len(parts))
        focus[[5,6,-2,-1]]=1
        raw_weight*=1.+3.*T(focus)[None]*(old_error>8)*(old_error<45)
    base = T(template); original = T(current)
    pose = torch.nn.Parameter(torch.zeros((n,len(UPPER),3),device=base.device))
    bend = torch.nn.Parameter(torch.zeros((n,2,1),device=base.device))
    p = T(joints[:,0]); q = T(root); C = T(centre); lengths = T(radius)
    P,Tan = T(pole),T(tangent)
    original_knee = T(knee)
    # Mid-exposure projection displacement plus change in rolling-row motion.
    base_xyz = T(np.concatenate([xyz0,knee],axis=1))
    if surface_motion:
        physical_ids=[0,5,6,7,8,9,10,16,31]
        body_rays=[]
        for ii in np.array_split(np.arange(n),80):
            jac=motion.camera.with_jacobian(xyz0[ii][:,physical_ids]/ratio,ii)[1]
            body_rays.append(unit(np.cross(jac[:,:,0],jac[:,:,1])))
        depth_axis=T(np.concatenate(body_rays))
        local_depth=rotate(q[:,None].transpose(-1,-2),depth_axis)
    fixed = parent_uv-project(base_xyz)
    readout = T(motion.camera.readout_times(np.arange(n))/.02)[:,None,None]
    def rolling(uv):
        step = uv.diff(dim=0)*same[:,None,None]
        alpha = readout*(uv[...,1:].detach().clamp(0,1079)/1079.-.5)
        return alpha*torch.where(alpha>0,torch.cat((step,step[-1:])),torch.cat((step[:1],step)))
    base_roll = rolling(project(base_xyz)).detach()
    index = {int(k):i for i,k in enumerate(UPPER)}
    def forward():
        delta=angular_limit*pose/(1.+pose.square().sum(-1,keepdim=True)).sqrt() if refinement else pose
        local = base@matrix(qexp(delta))
        positions = {0:p}; frames = {0:q}
        for k in UPPER:
            positions[k] = positions[par[k]]+rotate(frames[par[k]],bone[k])
            frames[k] = frames[par[k]]@local[:,index[k]]
        nodes = torch.stack([positions[k] for k in anchors],1)+rotate(torch.stack([frames[k] for k in anchors],1),offsets)
        fitted_pole = P*torch.cos(bend)+Tan*torch.sin(bend)
        knees = C+lengths*fitted_pole
        uv = project(torch.cat((nodes,knees),1))
        shoulder=rotate(q.transpose(-1,-2),positions[16]-positions[17])
        shoulder=shoulder/shoulder.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
        skin=nodes[:,[0,5,6,7,8,9,10,16,31]]
        return local,uv+fixed+rolling(uv)-base_roll,knees,fitted_pole,positions[20]+rotate(frames[20],wrist_offset),shoulder,q.transpose(-1,-2)@frames[9],skin
    grip_points = T(segment)
    line = grip_points[:,1]-grip_points[:,0]
    physical_step=torch.ones_like(same) if continuous else same
    physical_triplet=physical_step[1:]*physical_step[:-1]
    held = T(grip_mask)
    flight_weight = T(flights)
    radial_frame = T(root[:,None].swapaxes(-1,-2))
    opt = torch.optim.Adam([pose,bend],lr=.016)
    for step in range(steps):
        if step in (steps//2,steps*3//4,steps*9//10):opt.param_groups[0]['lr']*=.48
        opt.zero_grad()
        local,uv,knees,_,hand,shoulder,chest,skin = forward()
        motion_error = (uv.diff(dim=0)-source_flow).norm(dim=-1)
        error = (uv-raw_target).norm(dim=-1)
        loss_image = wm(hub((uv-target).norm(dim=-1),5),confidence)+wm(hub(error,5),raw_weight)
        loss_guard = wm(hub((error-old_error).clamp_min(0),4),raw_weight*(1+3*(old_error<12))) 
        velocity = local[:-1].transpose(-1,-2)@local[1:]
        acc = velocity.diff(dim=0).square().mean((2,3))
        turn = torch.linalg.matrix_norm(velocity-torch.eye(3,device=base.device))
        local_knee = rotate(radial_frame,knees-C)
        hip_acc = local_knee.diff(dim=0).diff(dim=0).square().mean((1,2))
        frac = ((hand-grip_points[:,0])*line).sum(-1)/line.square().sum(-1).clamp_min(1.e-9)
        gap = (hand-grip_points[:,0]-frac.clamp(0,1)[:,None]*line).norm(dim=-1)
        loss = loss_image+9*loss_guard+.9*wm(hub(motion_error,4),flow_weight)
        loss += 9000*wm(acc.mean(-1),physical_triplet)+1300*wm((turn-.39).clamp_min(0).square().mean(-1),physical_step)
        loss += 110*pose.square().mean()+2200*wm((local-original).square().mean((1,2,3)),flight_weight)
        loss += 240000*wm(hip_acc,physical_triplet)+700*(knees-original_knee).square().mean()
        loss += 200000*wm((gap-.010).clamp_min(0).square(),held)+3*wm((uv-parent_uv).square().sum(-1),protected)
        if refinement:
            # Guard against synchronized inverse twists of adjacent spine
            # joints, which can put both wrists back onto the right pixels.
            hinge=(shoulder-guide_axis).norm(dim=-1)
            chest_diff=torch.linalg.matrix_norm(chest-guide_chest)
            loss+=22000*(hinge-.16).clamp_min(0).square().mean()
            loss+=5000*(chest_diff-.46).clamp_min(0).square().mean()
            if continuous:
                loss+=6500*(torso_twist(chest).abs()-twist_limit).clamp_min(0).square().mean()
                loss+=1800*(acc.clamp_min(1.e-14).sqrt()-.115).clamp_min(0).square().mean()
                loss+=.1*wm((uv-manual).square().sum(-1),manual_weight)
        if surface_motion:
            # Small simultaneous shoulder/elbow rotations can add to a large
            # oscillation at the wrist. Measure what moves on the body, both
            # relative to the pelvis and in the rink, at the actual frame rate.
            coupled=rotate(q[:,None].transpose(-1,-2),skin-p[:,None])
            local_diff=coupled.diff(n=2,dim=0)
            rink_diff=skin.diff(n=2,dim=0)
            skin_acc=local_diff.norm(dim=-1)
            loss+=surface_gain*(72000*skin_acc.square().mean()+46000*(skin_acc-.035).clamp_min(0).square().mean()
                                +38000*rink_diff.square().mean())
            loss+=(1.-surface_gain)*(35000*(local_diff*local_depth[1:-1]).sum(-1).square().mean()
                                     +25000*(rink_diff*depth_axis[1:-1]).sum(-1).square().mean())
        if not torch.isfinite(loss):raise ValueError('Non-finite articulation fit')
        loss.backward();opt.step()
        if step%30==0 or step+1==steps:log('fit',step=step,image=float(loss_image.detach()),guard=float(loss_guard.detach()),loss=float(loss.detach()))
    with torch.no_grad():
        local,_,_,fitted_pole,*_ = forward()
    upper=local.cpu().numpy().astype('f8')
    if refinement:
        upper=transition(current,upper,ramp_from(flights,2,9))
    data = dict(csk_pose_quat=quats(upper),
                csk_pole=fitted_pole.cpu().numpy().astype('f8'),csk_leg_frame_quat=quats(leg_guides))
    if refinement:
        evidence=WORK/'articulation/pixel_errors.npz'
        with np.load(evidence) as new,np.load(PARENT/'pixel_errors.npz') as old:
            np.testing.assert_array_equal(old['pts'],new['pts'])
            bad=flights.copy()
            for k in ('boot','steel'):
                a,b=old[k],new[k]
                bad |= np.any((b-a>.30)|(np.isfinite(a)&~np.isfinite(b))|(new['missed_'+k]>old['missed_'+k]),axis=1)
        # Either shin can hide the other shoe. Protect both leg chains where
        # the full depth-tested rendering lost a registered material reading.
        weight=ramp_from(bad,2,7)
        data.update(csk_previous_pole=old_pole,csk_leg_fit_weight=np.repeat(weight[:,None],2,axis=1))
        if continuous:
            # A shin that clipped a measured shoe motivates a local pose
            # adjustment. Transport that adjustment along the moving bone.
            # Reinstating individual old knee/ankle samples recreates their
            # isolated axial flips during the crouching and crossing poses.
            with np.load(evidence) as new,np.load(PARENT/'pixel_errors.npz') as old:
                excess=np.maximum.reduce([np.nan_to_num(new[k]-old[k],nan=0.) for k in ('boot','steel')])
            priority=np.clip((excess.max(axis=1)-.18)/1.4,0,4)
            def local_bias(delta):
                h=priority.reshape(-1,*([1]*(delta.ndim-1)))
                total=gaussian_filter1d(h,2.5,axis=0,mode='nearest')
                return gaussian_filter1d(delta*h,2.5,axis=0,mode='nearest')/(total+.06)
            relative=leg_guides.swapaxes(-1,-2)@root_rel
            delta=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(n,2,2,3)
            biased=leg_guides@Rotation.from_rotvec(local_bias(delta).reshape(-1,3)).as_matrix().reshape(leg_guides.shape)
            old_dir=unit(old_pole-axis3*(old_pole*axis3).sum(-1,keepdims=True))
            fresh=data['csk_pole']
            phi=np.arctan2((np.cross(fresh,old_dir)*axis3).sum(-1),(fresh*old_dir).sum(-1))
            phi=local_bias(phi)[...,None]
            data['csk_pole']=fresh*np.cos(phi)+np.cross(axis3,fresh)*np.sin(phi)
            data['csk_leg_frame_quat']=quats(biased)
            weight=ramp_from(flights,2,8)
            data['csk_leg_fit_weight']=np.repeat(weight[:,None],2,axis=1)
    summary = json.loads((PARENT/'fit_summary.json').read_text('utf8'))
    source = json.loads((PARENT/'source.json').read_text('utf8'))
    summary['articulation_refit'] = dict(parent=key,exposures=n,source_seconds=clock[[0,-1]].tolist(),
        track_sha256=digest(WORK/'visible_flow/limb_tracks.npz'),steps=steps,
        method='Pelvis-relative axial leg frames, fixed boot motion, source and flow fitted local body rotations and knee circles.')
    if refinement:
        summary['articulation_refit'].update(occlusion_review_sha256=digest(evidence),leg_blend_below_one=int((weight<1).sum()),
            torso_reference='Pelvis-relative 3D shoulder and chest agreement between preceding reconstruction and raw pose prior.')
    if continuous:
        summary['articulation_refit'].update(continuous_across_camera_cuts=True,source_occlusion_bias='Transported across adjacent frames in local leg coordinates.')
    if surface_motion:
        summary['articulation_refit'].update(end_effector_motion='Fit consecutive spatial increments of head, arms and hands in the rink and pelvis frames.',image_plane_smoothing=surface_gain)
    source['single_programme_joint_trajectory'] = summary
    write(OUT/'fit_summary.json',summary);write(OUT/'source.json',source)
    for name in ('candidate','trajectory'):
        with np.load(PARENT/(name+'.npz')) as z:packet=dict(z)
        packet.update(data)
        if name=='candidate':packet['source_evidence_sha256']=digest(OUT/'source.json')
        else:packet['candidate_sha256']=digest(OUT/'candidate.npz')
        temp=OUT/(name+'.pending.npz')
        np.savez_compressed(temp,**packet);temp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):shutil.copyfile(PARENT/name,OUT/name)
    log('saved',candidate=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--steps',type=int,default=165)
    cli.add_argument('--refine',action='store_true')
    cli.add_argument('--continuous',action='store_true')
    cli.add_argument('--surface-motion',action='store_true')
    cli.add_argument('--image-plane-weight',type=float,default=1.)
    args=cli.parse_args()
    if args.refine:OUT=WORK/'articulation_final'
    if args.continuous:OUT=WORK/'continuous_articulation'
    if args.surface_motion:OUT=WORK/'body_surface_motion'
    if args.image_plane_weight!=1:
        if not args.surface_motion or not 0<args.image_plane_weight<1:cli.error('image plane weight requires surface motion and must be in (0,1]')
        OUT=WORK/'observed_surface_motion'
    fit(args.steps,args.refine or args.continuous or args.surface_motion,args.continuous or args.surface_motion,args.surface_motion,args.image_plane_weight)

