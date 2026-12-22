"""Fit one continuous Okada programme state to body, equipment and ice observations."""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.sparse import eye, hstack, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from runner_image_review import WORK, ROOT, OBS, digest, write
from fit_transitions import prepared, bind
from runner_material_offset import estimate
from runner_foot_identity_review import run as assign_feet
from runner_inertial_motion import athlete_com
from runner_leg_contact import leg_geometry, solve_leg, unit
from source_joint_refit import POLICY, save
from opening_support import samples
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference, curve_metadata
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.continuous_physics import ContinuousMassGeometry
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail
from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
from calibration.program_tracking.body_tracking.skate_physics import batch_features

PARENT = WORK / 'skater_motion'
OUTPUT = WORK / 'programme_fit'
LEG = np.array([1, 2, 4, 5, 7, 8])


def material():
    file = ROOT / (PARENT.name + '_material_translation.npz')
    if not file.exists():
        assign_feet(PARENT.name)
        estimate(PARENT.name, 'associated')
    with np.load(file) as z:
        assert str(z['parent']) == digest(PARENT / 'candidate.npz')
        return {k: z[k] for k in ('pts','world_m','source_shift_px','weight')}


def root_path(ref, cam, obs, mode, evidence):
    """Solve horizontal spline controls using common athlete/gear displacement and COM dynamics."""
    curve = ref.absolute_curve
    ratio = ref.binding.ratio
    clock = ref.times
    half = np.linspace(clock[0], clock[-1], len(clock)*2-1)
    mass = ContinuousMassGeometry(ref)
    com = np.concatenate([athlete_com(ref, mass, t) for t in np.array_split(half, 66)])
    B = curve.basis_sparse(half).tocsr()
    # The old four photographed flight cores already have a well-constrained horizontal velocity.
    frozen=samples(ref,POLICY)
    free = np.setdiff1d(np.arange(B.shape[1]), np.unique(curve.basis_sparse(frozen).indices))
    B = B[:,free]
    native = B[::2]
    joint_ids = [5,6,11,12]
    points = obs['COCO_world_mid'][:,joint_ids]
    predicted = obs['COCO_uv'][:,joint_ids]
    orig = obs['source_uv_native'][:,joint_ids]
    allowed = obs['source_observation_objective_use'][:,joint_ids] & np.isfinite(orig).all(2)
    pos = np.concatenate([points, obs['skate_origin_world_mid']], axis=1)
    grad = []
    for ids in np.array_split(np.arange(len(clock)), 32):
        grad.append(cam.with_jacobian(pos[ids]/ratio, ids)[1][:,:,:,:2]/ratio)
    jac = np.concatenate(grad)
    residual = np.concatenate([np.where(allowed[:,:,None],orig-predicted,0),evidence['source_shift_px']],axis=1)
    weights = np.c_[allowed, 3*evidence['weight']]
    rows, goals = [], []
    for j in range(pos.shape[1]):
        w = np.sqrt(weights[:,j] / np.sqrt(1+(np.linalg.norm(residual[:,j],axis=1)/6.)**2))
        for a in range(2):
            rows.append(hstack([native.multiply((w*jac[:,j,a,k])[:,None]) for k in range(2)]))
            goals.append(w*residual[:,j,a])
    dt = half[1]-half[0]
    acc = np.diff(com[:,:2],n=2,axis=0)/dt**2
    # A support leg may turn or push. Only damp large accelerations there. All
    # horizontal acceleration in a fully airborne interval is fit to zero.
    decision = mode['decision']
    air = (decision[:-1]==0)&(decision[1:]==0)
    core = np.zeros(len(half),bool)
    core[1::2] = air
    core[2:-2:2] = air[:-1]&air[1:]
    actual = np.linalg.norm(acc,axis=1)
    limit = np.where(core[1:-1],0.,9.80665)
    target = -acc*np.maximum(0,1-limit/np.maximum(.01,actual))[:,None]
    second = (B[2:] - 2*B[1:-1] + B[:-2])/dt**2
    # Both hands of every camera edit are in this same operator.
    smooth=np.where(core[1:-1],28.,1.)
    second=second.multiply(smooth[:,None]).tocsr()
    target*=smooth[:,None]
    null = second*0
    reg = eye(len(free),format='csr')
    for k in range(2):
        rows.append(hstack((second,null) if k==0 else (null,second)))
        goals.append(target[:,k])
        rows.append(hstack((reg,reg*0) if k==0 else (reg*0,reg))*3)
        goals.append(np.zeros(len(free)))
    A = vstack(rows,format='csr')
    rhs = np.concatenate(goals)
    sol = spsolve((A.T@A).tocsc(), A.T@rhs).reshape(2,-1).T
    change = np.zeros_like(curve.position_controls)
    change[free,:2] = sol / ratio
    shift = B@sol
    return curve.position_controls+change, shift[::2], {
        'largest_20ms_COM_step_before_m':float(np.max(np.linalg.norm(np.diff(com[::2],axis=0),axis=1))),
        'largest_20ms_COM_step_after_root_update_m':float(np.max(np.linalg.norm(np.diff(com[::2]+np.c_[shift[::2],np.zeros(len(clock))],axis=0),axis=1))),
        'horizontal_change_p50_p95_max_m':np.percentile(np.linalg.norm(shift,axis=1),[50,95,100]).tolist()}


def contact_projection(ref, q, modes, stature_ratio=1., *, preserve_bend=False, windows=None):
    """Retract residual vertical errors into the legs while retaining ankle orientation."""
    blade=BladeTrajectory(PARENT/'trajectory.npz')
    blade.bones=blade.bones*stature_ratio
    tracks=np.r_[0,LEG]
    t=q.detail.seconds+blade.source_origin
    source=modes['pts']/12800.
    safe=np.clip(t,source[0],source[-1])
    support=modes['conditional_foot'].copy()
    support[source<=23.96]=True
    weights=np.stack([np.interp(safe,source,support[:,i].astype(float)) for i in range(2)],1)
    weights=weights**2*(3-2*weights)
    detail=q.detail.vectors.copy()
    compact=JointRotationDetail(np.arange(1,7),q.detail.seconds,detail)
    def set_pelvis(p):
        blade.curve=AbsoluteMotionCurve(q.knots,p,q.rotation_controls[:,tracks],
            q.edge_reference_quaternion[:,tracks],detail=compact)
    set_pelvis(q.position_controls)
    indices=np.arange(len(t)) if windows is None else np.flatnonzero(np.logical_or.reduce([(safe>=lo)&(safe<=hi) for lo,hi in windows]))
    grid=np.array_split(indices,(len(indices)+511)//512)
    # A steel-only height equation can place the heel or the side of the shell
    # through the ice at a large ankle roll. Correct only the necessary tilt.
    shell=ref.binding.deform(ref.binding.packet()['upper'],ref.binding.rigid_upper_shape[None])[0]
    def gap(rot):
        origin=np.zeros(rot.shape[:-1])
        feat=batch_features(ref.binding,rot,origin)
        steel=np.isin(feat['semantics'],['runner','toe_pick'])
        low=feat['height'][...,steel].min(-1)
        upper=np.einsum('nfj,fvj->nfv',rot[:,:,2],shell).min(-1)*ref.binding.ratio
        return np.minimum(feat['height'].min(-1),upper)-low
    for i in grid:
        current=blade(safe[i])
        rr=current['boot_rotation']
        oldgap=gap(rr)
        need=(oldgap<-.00002)&(weights[i]*current['lowest_steel_m'][:,:,2]+.00002>current['lowest_steel_m'][:,:,2]+oldgap)
        if preserve_bend:
            need &= weights[i]>0
        if not need.any():
            continue
        retain=need.any(1)
        i=i[retain];need=need[retain];rr=rr[retain]
        yaw=np.arctan2(rr[:,:,1,0],rr[:,:,0,0])
        yawvec=np.zeros((*yaw.shape,3));yawvec[:,:,2]=yaw
        upright=Rotation.from_rotvec(yawvec.reshape(-1,3)).as_matrix().reshape(rr.shape)
        change=Rotation.from_matrix((upright@rr.swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(*yaw.shape,3)
        lo=np.zeros_like(yaw);hi=need.astype(float)
        for _ in range(15):
            mid=(lo+hi)/2
            trial=Rotation.from_rotvec((change*mid[...,None]).reshape(-1,3)).as_matrix().reshape(rr.shape)@rr
            invalid=gap(trial)<-.00001
            lo=np.where(invalid,mid,lo);hi=np.where(invalid,hi,mid)
        adjust=Rotation.from_rotvec((change*hi[...,None]).reshape(-1,3)).as_matrix().reshape(rr.shape)
        _,(_,_,ga)=leg_geometry(blade,safe[i])
        previous=Rotation.from_rotvec(detail[i,4:].reshape(-1,3)).as_matrix().reshape(rr.shape)
        detail[i,4:]=Rotation.from_matrix((previous@ga.swapaxes(-1,-2)@adjust@ga).reshape(-1,3,3)).as_rotvec().reshape(len(i),2,3)
    compact=JointRotationDetail(np.arange(1,7),q.detail.seconds,detail)
    set_pelvis(q.position_controls)
    below=np.zeros(len(q.position_controls))
    for i in grid:
        current=blade(safe[i]);h=current['lowest_steel_m'][:,:,2]
        floor=np.where(weights[i]>=1,0,-gap(current['boot_rotation']))
        dz=np.maximum(floor,np.maximum(0,h)*(1-weights[i]))-h
        (hip,knee,ankle),_=leg_geometry(blade,safe[i])
        limb=ankle-hip
        lengths=np.linalg.norm(knee-hip,axis=-1)+np.linalg.norm(ankle-knee,axis=-1)
        reach=np.maximum(np.linalg.norm(limb,axis=-1),.999*lengths)
        vertical=np.sqrt(np.maximum(0,reach**2-np.sum(limb[:,:,:2]**2,axis=-1)))
        need=np.minimum(0,limb[:,:,2]+dz+vertical).min(1)
        B=q.basis_sparse(safe[i]-blade.source_origin).tocoo()
        np.minimum.at(below,B.col,need[B.row])
    position=q.position_controls.copy()
    position[:,2]+=below/blade.ratio
    set_pelvis(position)
    axis=authored_bases(ref.body.J)[:2,:,0]
    for i in grid:
        current=blade(safe[i]);h=current['lowest_steel_m'][:,:,2]
        floor=np.where(weights[i]>=1,0,-gap(current['boot_rotation']))
        target=np.maximum(floor,np.maximum(0,h)*(1-weights[i]))
        pole=None
        if preserve_bend:
            (a,k,b),_=leg_geometry(blade,safe[i])
            ax=unit(b-a)
            pole=unit(k-a-ax*((k-a)*ax).sum(-1,keepdims=True))
        add,*_=solve_leg(blade,safe[i],target,np.ones(len(i),bool),np.zeros((len(i),2,3)),axis,bend_pole=pole)
        old=Rotation.from_rotvec(detail[i].reshape(-1,3))
        detail[i]=(old*Rotation.from_rotvec(add.reshape(-1,3))).as_rotvec().reshape(len(i),6,3)
    return AbsoluteMotionCurve(q.knots,position,q.rotation_controls,q.edge_reference_quaternion,
        q.axial_rotation,JointRotationDetail(LEG,q.detail.seconds,detail))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    dest=args.output.resolve()
    if dest == PARENT.resolve():
        raise ValueError('Choose a new output path')
    dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    def record(**values):
        with (dest/'fit.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(dict(elapsed_s=round(time.monotonic()-start,2),**values),allow_nan=False)+'\n')
    record(event='start',parent=str(PARENT),device='CUDA',source_seconds=[22.12,188.68])
    ref,cam,_,doc,packet=bind(prepared,PARENT/'source.json',PARENT/'candidate.npz')
    source_rot=ref.relative_skate_curve.rotation_controls
    np.testing.assert_allclose(source_rot,np.broadcast_to(source_rot[:1],source_rot.shape),atol=1e-12)
    with np.load(PARENT/'result.npz') as previous:
        rigid=np.median(previous['upper_deformation_mid'],axis=0)
    ref.binding.rigid_upper_shape=rigid
    packet=dict(packet,rigid_upper_shape=rigid)
    evidence=material()
    with np.load(PARENT/'modes.npz') as z:
        mode=dict(z)
    np.testing.assert_array_equal(evidence['pts'],mode['pts'])
    with np.load(PARENT/'result.npz') as obs:
        position,_,root_stats=root_path(ref,cam,obs,mode,evidence)
    print('COM',root_stats,flush=True)
    from single_motion_upper import fit_joint
    base=ref.absolute_curve
    interim=AbsoluteMotionCurve(base.knots,position,base.rotation_controls,base.edge_reference_quaternion,base.axial_rotation,base.detail)
    from single_motion_hands import FILE,read_source
    if not FILE.exists():
        read_source()
    import hashlib
    hashes=[digest(Path(__file__).with_name(name)) for name in ('single_motion_upper.py','single_motion_feet.py','single_motion_hands.py')]
    key=hashlib.sha256(position.tobytes()+''.join([digest(FILE),digest(PARENT/'candidate.npz'),*hashes]).encode()).hexdigest()
    checkpoint=dest/('optimized_'+key[:16]+'.npz')
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            position,rotation,lift,hand_vectors=(z[k] for k in ('position','rotation','lift','hands'))
            arm_stats=json.loads(str(z['stats']))
    else:
        position,rotation,lift,hand_vectors,arm_stats=fit_joint(ref,cam,interim,PARENT,
            lambda step,terms,lr:record(event='objective',step=step,terms=terms,learning_rate=lr))
        pending=checkpoint.with_suffix('.pending.npz')
        np.savez_compressed(pending,position=position,rotation=rotation,lift=lift,hands=hand_vectors,stats=json.dumps(arm_stats))
        pending.replace(checkpoint)
    from shared_stature import apply_body_scale
    scale=ref.body.scale*arm_stats['stature_ratio']
    apply_body_scale(ref,scale)
    packet['fitted_programme_body_scale']=np.asarray(scale)
    packet.update(fitted_hand_pose_seconds=ref.times,fitted_hand_pose_rotvec=hand_vectors)
    q=AbsoluteMotionCurve(base.knots,position,rotation,lift,base.axial_rotation,base.detail)
    q=contact_projection(ref,q,mode,arm_stats['stature_ratio'])
    q.check_continuous_edge_update(base)
    identity=digest(PARENT/'candidate.npz')
    report=dict(stage='single_programme_joint_trajectory',parent=identity,root=root_stats,joint=arm_stats,
                source_seconds=[22.12,188.68],source_time_base=[1,12800],method=digest(__file__),hand_observations=digest(FILE),
                hidden_motion='continuous fitted estimate',source_metric_scale_verified=False)
    doc['single_programme_joint_trajectory']=report
    write(dest/'source.json',doc)
    save(dest,'candidate.npz',packet|curve_metadata(q),q,absolute_reference(ref,q),report)
    with np.load(PARENT/'trajectory.npz') as z:
        traj=dict(z)
    traj.update(position=q.position_controls,bones=traj['bones']*arm_stats['stature_ratio'],rotations=q.rotation_controls[:,[0,1,2,4,5,7,8]],chart=q.edge_reference_quaternion[:,[0,1,2,4,5,7,8]],
        detail_vectors=q.detail.vectors,candidate_sha256=digest(dest/'candidate.npz'))
    np.savez_compressed(dest/'trajectory.npz',**traj)
    shutil.copyfile(PARENT/'modes.npz',dest/'modes.npz')
    write(dest/'fit_summary.json',report)
    print('saved',dest,flush=True)


if __name__=='__main__':
    main()
