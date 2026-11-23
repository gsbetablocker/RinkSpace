"""Resolve residual contact within the articulated limb at native and intervening times."""
import json
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from runner_image_review import ROOT, WORK, OBS, read_json, write, digest
from fit_transitions import bind, prepared
from source_joint_refit import save
from calibration.program_tracking.body_tracking.absolute_motion_curve import AbsoluteMotionCurve
from calibration.program_tracking.body_tracking.absolute_motion_state import absolute_reference, curve_metadata, evaluate_curve
from calibration.program_tracking.body_tracking.blade_trajectory import BladeTrajectory
from calibration.program_tracking.body_tracking.joint_rotation_detail import JointRotationDetail


def unit(vector):
    return vector / np.maximum(1e-12, np.linalg.norm(vector, axis=-1, keepdims=True))


def align(start, end):
    a, b = unit(start), unit(end)
    cross = np.cross(a, b)
    angle = np.arctan2(np.linalg.norm(cross, axis=-1), np.sum(a*b, axis=-1))
    return Rotation.from_rotvec((unit(cross)*angle[..., None]).reshape(-1, 3)).as_matrix().reshape(*angle.shape, 3, 3)


def turn(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def inverse(matrix):
    return matrix.swapaxes(-1, -2)


def leg_geometry(fn, times):
    state = evaluate_curve(fn.curve, times-fn.source_origin)
    frames = state['rotations']
    pos, rot = state['P'][:, None]*fn.ratio, frames[:, :1]
    centers, global_frames = [], []
    for i, first in enumerate((1, 3, 5)):
        pos = pos + turn(rot, fn.bones[i]*fn.ratio)
        rot = rot @ frames[:, first:first+2]
        centers.append(pos)
        global_frames.append(rot)
    return centers, global_frames


def support(t, source, cond, shots, excluded):
    i = np.clip(np.searchsorted(source, t, side='right')-1, 0, len(source)-1)
    j = np.minimum(i+1, len(source)-1)
    x = np.clip((t-source[i])*50, 0, 1)
    u = (x*x*(3-2*x))[:,None]
    same = shots[i] == shots[j]
    weight = (1-u)*cond[i] + u*cond[j]
    active = ~excluded[i] & ~excluded[j] & (t>23.96) & (same | (x < 1.e-8))
    return weight, active, same & ~excluded[i] & ~excluded[j] & (t>23.96)


def target_heights(t, source, cond, w, active, reference_height, source_height):
    i=np.clip(np.searchsorted(source,t,side='right')-1,0,len(source)-1)
    j=np.minimum(i+1,len(source)-1)
    x=np.clip((t-source[i])*50,0,1)[:,None]
    u=x*x*(3-2*x)
    # In the single exposure straddling contact only remove error found at the
    # supporting boundary. An airborne foot can approach or leave the ice freely.
    bound=(1-u)*np.where(cond[i],source_height[i],0.)+u*np.where(cond[j],source_height[j],0.)
    desired=np.where(w>1-1e-10,0.,np.maximum(0.,reference_height-bound))
    return np.where(active[:,None],desired,reference_height)


def solve_leg(fn, t, desired, active, material, knee_axis, *, bend_pole=None, full_reach=False):
    (hip, knee, ankle), (gh, gk, ga) = leg_geometry(fn,t)
    old = fn(t)['lowest_steel_m'][:,:,2]
    dz = np.where(active[:,None], desired-old, 0)
    target = ankle.copy()
    target[:,:,2] += dz
    thigh = knee-hip
    shank = ankle-knee
    a = np.linalg.norm(thigh,axis=-1)
    b = np.linalg.norm(shank,axis=-1)
    # Give source-constrained contact priority. A visible boundary can shift a
    # leg only in the portion of its reachable sphere available after contact.
    # Radial projection is non-expansive, even near a vertical, straight leg.
    baseline=target-hip
    reach=np.linalg.norm(baseline,axis=-1)
    baseline*=np.minimum(1.,(a+b)/np.maximum(reach,1e-10))[...,None]
    length=np.linalg.norm(baseline,axis=-1)
    cap=a+b if full_reach else length+.52*(a+b-length)
    v=np.where(active[:,None,None],material,0.)
    p=np.sum(v*v,axis=-1);q=np.sum(baseline*v,axis=-1)
    margin=np.maximum(0,cap*cap-length*length)
    alpha=np.clip((-q+np.sqrt(np.maximum(0,q*q+p*margin)))/np.maximum(p,1e-18),0,1)
    difference=baseline+alpha[...,None]*v
    target=hip+difference
    direction = unit(difference)
    d = np.linalg.norm(difference,axis=-1)
    if np.any(d < abs(a-b)-1e-8):
        raise ValueError('Contact target would fold knee past the reachable inner sphere')
    old_axis = unit(ankle-hip)
    old_perp = thigh-old_axis*np.sum(thigh*old_axis,axis=-1,keepdims=True)
    old_radius = np.linalg.norm(old_perp,axis=-1)
    split = (a*a-b*b+d*d)/(2*np.maximum(1e-12,d))
    radius = np.sqrt(np.maximum(0,a*a-split*split))
    # A straight leg has no observed bend plane. Near extension choose the forward
    # knee bend from its shaped hinge. The reconstructed knee must not whip around
    # the hip-to-ankle axis when the source passes through zero flexion.
    front=unit(-np.cross(turn(gk,knee_axis),old_axis))
    side=np.cross(old_axis,front)
    theta=np.arctan2(np.sum(old_perp*side,axis=-1),np.sum(old_perp*front,axis=-1))
    confidence=np.clip(old_radius/np.maximum(.003,.82*radius),0,1)
    confidence=confidence**2*(3-2*confidence)
    theta*=confidence
    pole=front*np.cos(theta)[...,None]+side*np.sin(theta)[...,None]
    pole=turn(align(old_axis,direction),pole)
    if bend_pole is not None:
        supplied=np.isfinite(bend_pole).all(-1)
        override=np.nan_to_num(bend_pole)
        override=unit(override-direction*(override*direction).sum(-1,keepdims=True))
        pole=np.where(supplied[...,None],override,pole)
    new_knee = hip+split[...,None]*direction+radius[...,None]*pole
    top = align(thigh,new_knee-hip)
    mid = align(turn(top,shank),target-new_knee)
    m = top@gk
    new = np.concatenate([inverse(gh)@top@gh, inverse(m)@mid@m, inverse(mid@top@ga)@ga],axis=1)
    vector = Rotation.from_matrix(new.reshape(-1,3,3)).as_rotvec().reshape(len(t),6,3)
    # At an untouched time avoid roundoff at straight knees.
    for f in range(2):
        untouched=(abs(dz[:,f])<1e-12)&(np.linalg.norm(target[:,f,:2]-ankle[:,f,:2],axis=1)<1e-12)
        if bend_pole is not None:untouched &= ~supplied[:,f]
        vector[untouched,f::2] = 0.
    return vector, old, np.linalg.norm(target[:,:,:2]-ankle[:,:,:2],axis=-1), np.linalg.norm(new_knee-knee,axis=-1)


def stats(values):
    return np.percentile(values,[50,95,99,100]).tolist() if len(values) else []


def run(parent_name, dest_name):
    parent, dest = WORK/parent_name, WORK/dest_name
    dest.mkdir(exist_ok=True)
    fn = BladeTrajectory(parent/'trajectory.npz')
    with np.load(parent/'modes.npz') as z:
        source, cond, excluded = z['pts']/12800, z['conditional_foot'].astype(float), z['excluded']
    with np.load(OBS/'shoe_occlusion_source.npz') as z:
        shots = z['shot_ids']
    fit_hz=800
    clock = np.arange(round(source[0]*fit_hz),round(source[-1]*fit_hz)+1)/fit_hz
    original_equipment=BladeTrajectory(parent/'trajectory.npz')
    ref,_,_,doc,packet = bind(prepared,parent/'source.json',parent/'candidate.npz')
    from calibration.program_tracking.body_tracking.programme_joint_limits import authored_bases
    knee_axis=authored_bases(ref.body.J)[:2,:,0]
    source_height=np.concatenate([fn(t)['lowest_steel_m'][:,:,2] for t in np.array_split(source,18)])
    material_path=ROOT/(parent_name+'_material_translation.npz')
    if material_path.exists():
        with np.load(material_path) as z:
            np.testing.assert_array_equal(source,z['pts']/12800)
            if str(z['parent'])!=digest(parent/'candidate.npz'):raise ValueError('Material measurements refer to another trajectory')
            optical=z['world_m']
    else:optical=np.zeros((len(source),2,3))
    from scipy.interpolate import CubicSpline
    material_at=CubicSpline(source,optical,axis=0,bc_type='natural')
    original_anchors=source_height.copy()
    source_height=source_height+optical[:,:,2]
    # Preserve ankle XY even for a straight leg. A smooth pelvis correction
    # shared by both hips provides only the reach missing from the native pose.
    # Retaining part of the existing knee bend avoids an unstable straight-knee pole.
    base = fn.curve
    controls = base.position_controls.copy()
    shifts = np.zeros(len(controls))
    for t in np.array_split(clock, (len(clock)+511)//512):
        w, active, _ = support(t,source,cond,shots,excluded)
        (hip,knee,ankle),_ = leg_geometry(fn,t)
        height=fn(t)['lowest_steel_m'][:,:,2]
        desired=target_heights(t,source,cond,w,active,height,original_anchors)
        wish=np.minimum(0,desired-height)*active[:,None]
        limb=ankle-hip
        a=np.linalg.norm(knee-hip,axis=-1);b=np.linalg.norm(ankle-knee,axis=-1)
        current=np.linalg.norm(limb,axis=-1)
        longest=current+.45*(a+b-current)
        zlim=np.sqrt(np.maximum(0,longest**2-np.sum(limb[:,:,:2]**2,axis=-1)))
        need=np.minimum(0,limb[:,:,2]+wish+zlim).min(axis=1)
        basis=base.basis_sparse(t-fn.source_origin).tocoo()
        np.minimum.at(shifts,basis.col,need[basis.row])
    # Four adjacent B-spline coefficients are sufficient at any source time.
    # Their weighted average is no greater than the requested upper bound.
    lock=np.unique(base.basis_sparse(source[source<=23.96]-fn.source_origin).indices)
    shifts[lock]=0.
    controls[:,2]+=shifts/fn.ratio
    fn.curve=AbsoluteMotionCurve(base.knots,controls,base.rotation_controls,base.edge_reference_quaternion)
    pieces, old, apart, knee = [], [], [], []
    for t in np.array_split(clock, (len(clock)+511)//512):
        w, active, _ = support(t,source,cond,shots,excluded)
        height=original_equipment(t)['lowest_steel_m'][:,:,2]
        shift=material_at(t)
        desired=target_heights(t,source,cond,w,active,height,original_anchors)
        photograph=target_heights(t,source,cond,w,active,height+shift[:,:,2],source_height)
        shift[:,:,2]=photograph-desired
        v, h, xy, kk = solve_leg(fn,t,desired,active,shift,knee_axis)
        pieces.append(v); old.append(h); apart.append(xy); knee.append(kk)
    v = np.concatenate(pieces)
    base = fn.curve
    sec = clock-fn.source_origin
    if sec[0]>base.knots[3]:
        sec=np.r_[base.knots[3],sec];v=np.concatenate([v[:1],v])
    if sec[-1]<base.knots[-4]:
        sec=np.r_[sec,base.knots[-4]];v=np.concatenate([v,v[-1:]])
    orig = ref.absolute_curve
    native = JointRotationDetail(np.array([1,2,4,5,7,8]),sec,v)
    q = AbsoluteMotionCurve(orig.knots,controls,orig.rotation_controls,orig.edge_reference_quaternion,orig.axial_rotation,native)
    compact = JointRotationDetail(np.arange(1,7),sec,v)
    with np.load(parent/'trajectory.npz') as z:traj=dict(z)
    traj.update(compact.packet(),position=controls)
    np.savez_compressed(dest/'trajectory.npz',**traj)
    fitted = BladeTrajectory(dest/'trajectory.npz')
    # Interleaved times were never used to specify a correction. Check independent
    # native full-body FK as well as compact equipment and plane clearance.
    from calibration.program_tracking.body_tracking.skate_physics import fk_state
    new_ref=absolute_reference(ref,q)
    hbefore, hafter, penetration, horizontal, angles, unintended = [], [], [], [], [], []
    max_fk=0.; worst=(0.,0.,0)
    check_hz=2*fit_hz
    grid=np.arange(round(source[0]*check_hz),round(source[-1]*check_hz)+1)/check_hz
    for t in np.array_split(grid,(len(grid)+511)//512):
        w,valid,inside=support(t,source,cond,shots,excluded)
        use=(w>1-1e-8)&inside[:,None]
        a,b=original_equipment(t),fitted(t)
        pre,post=a['lowest_steel_m'][:,:,2],b['lowest_steel_m'][:,:,2]
        hbefore.extend(abs(pre[use])*100);hafter.extend(abs(post[use])*100)
        penetration.extend(np.maximum(0,-post[valid]).ravel()*100)
        horizontal.extend(np.linalg.norm((a['origin_m']-b['origin_m'])[:,:,:2],axis=-1).ravel()*100)
        intended=material_at(t)[:,:,:2]
        unintended.extend(np.linalg.norm((b['origin_m']-a['origin_m'])[:,:,:2]-intended,axis=-1).ravel()*100)
        angles.append(np.max(abs(a['boot_rotation']-b['boot_rotation'])))
        if use.any():
            i,j=np.unravel_index(np.argmax(np.where(use,abs(post),-1)),post.shape)
            if abs(post[i,j])*100>worst[0]:worst=(float(abs(post[i,j])*100),float(t[i]),int(j))
        fk=fk_state(new_ref,new_ref.at(t-fn.source_origin),np.zeros((len(t),69)))
        max_fk=max(max_fk,float(np.max(abs(fk['O']*fn.ratio-b['origin_m']))))
    if max_fk>1e-8:raise ValueError(('Full-body and compact skate disagree',max_fk))
    proof=dict(parent=digest(parent/'candidate.npz'),method=digest(__file__),fit_hz=fit_hz,check_hz=check_hz,order='P50,P95,P99,max',
        pelvis_control_change_cm=stats(abs(shifts)*100),support_samples=len(hafter),prior_stance_cm=stats(hbefore),stance_cm=stats(hafter),stance_peak=worst,
        below_plane_cm=stats(penetration),horizontal_ankle_change_cm=stats(horizontal),knee_change_cm=stats(np.concatenate(knee).ravel()*100),
        material_translation=digest(material_path) if material_path.exists() else None,unexpected_horizontal_cm=stats(unintended),
        rotation_max_matrix_change=float(max(angles)),full_equipment_m=max_fk,max_local_detail_deg=float(np.rad2deg(np.linalg.norm(v,axis=-1)).max()))
    doc['conditional_limb_contact']=proof;write(dest/'source.json',doc)
    prov=json.loads(str(packet['joint_source_fit_json']));prov.pop('contact',None)
    prov.update(mode=dest_name,conditional_limb_contact=proof)
    save(dest,'candidate.npz',dict(packet)|curve_metadata(q),q,new_ref,prov)
    traj['candidate_sha256']=digest(dest/'candidate.npz')
    np.savez_compressed(dest/'trajectory.npz',**traj)
    shutil.copyfile(parent/'modes.npz',dest/'modes.npz')
    contact=read_json(parent/'continuous_contact.json');contact.update(articulated_detail=proof)
    write(dest/'continuous_contact.json',contact);write(ROOT/(dest_name+'_leg_check.json'),proof)
    print(proof,flush=True)

if __name__=='__main__':
    run(*sys.argv[1:3])
