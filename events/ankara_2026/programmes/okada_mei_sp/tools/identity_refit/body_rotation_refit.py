"""Fit upper-body motion in local joint coordinates on the original Okada clock."""
import json
import shutil
import time

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from runner_image_review import WORK, digest, write
from fit_transitions import prepared
from fit_visible_flow import UPPER, lift, seed_frames, hub, wm
from joint_source_objective import LANDMARK, matrix, qexp
from joint_validation import JUMPS
from query_single_motion import ProgrammeMotion
from visual_body_controls import Projection, T, rotate


PARENT = WORK / 'axial_blades'
OLD = WORK / 'single_motion'
OUT = WORK / 'body_rotation'


def log(event, **fields):
    entry = dict(event=event, time=time.time(), **fields)
    print(entry, flush=True)
    with (OUT/'fit.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(entry)+'\n')


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def degrees(a, b):
    return np.rad2deg(np.arccos(np.clip((unit(a)*unit(b)).sum(-1), -1, 1)))


def source_intervals(active, clock):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [[float(clock[a]), float(clock[b-1])] for a,b in edges.reshape(-1,2)]


def geodesic(first, second, weight):
    shape = first.shape
    delta = Rotation.from_matrix((first.swapaxes(-1,-2) @ second).reshape(-1,3,3)).as_rotvec()
    delta = delta.reshape(*shape[:-2],3) * weight
    return first @ Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(shape)


def transition(first, second, gain):
    """Choose one continuous arc per joint throughout each transition."""
    result = first.copy()
    result[gain == 1] = second[gain == 1]
    ramp = (gain > 0) & (gain < 1)
    for lo, hi in np.flatnonzero(np.diff(np.r_[False,ramp,False])).reshape(-1,2):
        rel = first[lo:hi].swapaxes(-1,-2) @ second[lo:hi]
        shape = rel.shape
        q = lift(Rotation.from_matrix(rel.reshape(-1,3,3)).as_quat().reshape(*shape[:-2],4))
        middle = np.abs(gain[lo:hi]-.5).argmin()
        q *= np.where(q[middle,:,3]<0,-1.,1.)[None,:,None]
        n = np.linalg.norm(q[...,:3],axis=-1)
        rv = unit(q[...,:3]) * (2*np.arctan2(n,q[...,3])*gain[lo:hi,None])[...,None]
        result[lo:hi] = first[lo:hi] @ Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(shape)
    return result


def fit():
    OUT.mkdir(exist_ok=True)
    key = digest(PARENT/'candidate.npz')
    log('start', parent=key)
    m = ProgrammeMotion(PARENT)
    ratio = m.ref.binding.ratio
    clock = m.pts/12800.
    with np.load(PARENT/'result.npz') as z:
        assert str(z['transfer_parameter_sha256']) == key
        joints = z['native22_world_mid']
        root = z['Q_world_mid']
        current = z['local_R_mid'][:,UPPER-1]
        frames = z['native_body_FK_world_R_mid']
        palm = (frames[:,20].swapaxes(-1,-2) @ (z['grasp_palm_world_mid']-joints[:,20])[...,None])[...,0]
        segment = z['grasp_segment_world_mid']
        grip = json.loads(str(z['grasp_relations_json']))['grip_interval']
    with np.load(OLD/'result.npz') as z:
        np.testing.assert_array_equal(z['source_pts'],m.pts)
        old_joints = z['native22_world_mid']
        old_root = z['Q_world_mid']
        old = z['local_R_mid'][:,UPPER-1]
        old_global = z['native_body_FK_world_R_mid']
        ids = LANDMARK[:11]
        attach = (old_global[:,ids].swapaxes(-1,-2) @ (z['COCO_world_mid'][:,:11]-old_joints[:,ids])[...,None])[...,0]
    with np.load(prepared/'input.npz') as z:
        np.testing.assert_array_equal(z['pts'],m.pts)
        raw = z['pose_axis_angle'][:,UPPER-1]
        shot = z['shot_ids']
    raw = Rotation.from_rotvec(raw.reshape(-1,3)).as_matrix().reshape(old.shape)
    yaw_step = Rotation.from_matrix(root[:-1].swapaxes(-1,-2) @ root[1:]).magnitude()
    speed = gaussian_filter1d(np.r_[yaw_step[0],yaw_step],2.0)
    def body_axis(j,r):
        return (r.swapaxes(-1,-2) @ (j[:,16]-j[:,17])[...,None])[...,0]
    axis_error = degrees(body_axis(joints,root), body_axis(old_joints,old_root))
    jumps = np.logical_or.reduce([(clock >= a-.22) & (clock <= b+.24) for _,a,b in JUMPS])
    suspect = jumps | ((speed>np.deg2rad(10.0)) & (axis_error>40.))
    # Extend around the disturbed stretch, then smoothly rejoin the same old
    # branch on both sides. Visible cues at quiet times remain in the parent.
    distance = distance_transform_edt(~suspect)
    u = np.clip((20.-distance)/12.,0.,1.)
    gain = u**3*(10.+u*(-15.+6.*u))
    # These three source-registered hand relations have stronger evidence
    # than the generic keypoints used here. Preserve their fitted poses.
    protected = ((m.pts>=grip['start_pts']) & (m.pts<=grip['end_pts'])) | (
        (clock>=138.81) & (clock<=139.03)) | ((clock>=160.79) & (clock<=161.49))
    margin=np.clip((distance_transform_edt(~protected)-2.)/18.,0.,1.)
    gain=np.minimum(gain,margin**3*(10.+margin*(-15.+6.*margin)))
    ix = np.flatnonzero(gain>0)
    log('scope', exposures=len(ix), intervals=source_intervals(gain>0,clock))
    template = old.copy()
    for s in np.unique(shot):
        ids = np.flatnonzero(shot==s)
        template[ids] = seed_frames(old[ids],1.55)
        raw[ids] = seed_frames(raw[ids],1.0)
    # The single-view body prior supplies the axial twist about each bone.
    # During ordinary spins, retain the earlier programme articulation, which
    # includes the source-registered catch-foot hold.
    jump_weight = np.exp(-.5*(distance_transform_edt(~jumps)/7.)**2)
    template = geodesic(template,raw,.78*jump_weight[:,None,None])
    with np.load(WORK/'visible_flow'/'limb_tracks.npz') as z:
        np.testing.assert_array_equal(z['pts'],m.pts)
        target = z['xy'][ix,:11].copy()
        confidence = z['confidence'][ix,:11]
        accepted = z['accepted'][ix,:11]
    n = len(ix)
    parent = m.ref.body.parents[:22]
    bones = T((m.ref.body.J[:22]-m.ref.body.J[parent])*m.ref.body.scale*ratio)
    p = T(joints[ix,0]); q = T(root[ix]); base = T(template[ix])
    project = Projection(m)
    cam = m.camera
    step = T(cam.readout_times(ix)/.02)[:,None,None]
    landmarks = LANDMARK[:11]
    attachment = T(attach[ix])
    present = np.isfinite(target).all(-1)
    weight = T(present * accepted * np.clip((confidence-1.)/3.,0,1) * np.r_[np.full(5,.18),[1,1,1.1,1.1,1.25,1.25]])
    target = T(np.nan_to_num(target))
    index = {int(j):k for k,j in enumerate(UPPER)}
    root_pose = torch.zeros((n,len(UPPER),3), device=q.device, requires_grad=True)
    angular_radius = T(np.deg2rad([13,13,16,19,16,16,22,40,40,36,36,25,25]))[None,:,None]
    # Smooth bounded, relative rotations about parent frames. A camera-space
    # arm observation cannot undo a turn of the entire trunk.
    def state():
        delta = angular_radius * root_pose/(1.+root_pose.square().sum(-1,keepdim=True)).sqrt()
        local = base @ matrix(qexp(delta))
        j = {0:p}; r = {0:q}
        for k in UPPER:
            par = parent[k]
            j[k] = j[par]+rotate(r[par],bones[k])
            r[k] = r[par] @ local[:,index[k]]
        pos = torch.stack([j[k] for k in landmarks],1)
        orient = torch.stack([r[k] for k in landmarks],1)
        xyz = pos + rotate(orient,attachment)
        uv = project.proj(xyz/ratio,ix)
        return delta,local,uv,j,r
    held = T((m.pts[ix]>=grip['start_pts']) & (m.pts[ix]<=grip['end_pts']))
    palm_local=T(palm[ix]); seg=T(segment[ix]); line=seg[:,1]-seg[:,0]
    contiguous=T((np.diff(ix)==1)&(shot[ix[1:]]==shot[ix[:-1]]))
    scale = T(np.clip(np.linalg.norm(cam.with_jacobian(joints[ix,0,None]/ratio,ix)[1][:,0,:,2],axis=1)/ratio,100,1100) / 550.)[:,None]
    opt = torch.optim.Adam([root_pose],lr=.045)
    for k in range(190):
        if k in (105,155):opt.param_groups[0]['lr']*=.45
        opt.zero_grad()
        delta,local,uv,j,r = state()
        diff = (uv[1:]-uv[:-1])*contiguous[:,None,None]
        delta_uv = torch.cat((diff,diff[-1:]))
        prev_uv = torch.cat((diff[:1],diff))
        alpha = step*(uv[...,1:].detach().clamp(0,1079)/1079.-.5)
        measured = uv + alpha*torch.where(alpha>0,delta_uv,prev_uv)
        pix = wm(hub((measured-target).norm(dim=-1)/scale,7.),weight)
        d1 = delta[1:]-delta[:-1]
        smooth = wm(d1.square().mean((1,2)),contiguous)
        smooth2 = wm((d1[1:]-d1[:-1]).square().mean((1,2)),contiguous[1:]*contiguous[:-1])
        # Penalize the physical local changes as well as changes to the fit.
        local_step=local[:-1].transpose(-1,-2)@local[1:]
        accel=wm(local_step.diff(dim=0).square().mean((1,2,3)),contiguous[1:]*contiguous[:-1])
        # Excess is measured about the rotating parent. Whole-body spin has
        # zero cost here, including when the pelvis turns quickly in flight.
        stride=torch.linalg.matrix_norm(local_step-torch.eye(3,device=q.device))
        rapid=wm((stride-.50).clamp_min(0).square().mean(-1),contiguous)
        hand=j[20]+rotate(r[20],palm_local)
        u=((hand-seg[:,0])*line).sum(-1)/line.square().sum(-1).clamp_min(1.e-9)
        gap=(hand-seg[:,0]-u.clamp(0,1)[:,None]*line).norm(dim=-1)
        grasp=wm((gap-.014).clamp_min(0).square(),held)
        loss=pix+350*delta.square().mean()+11500*smooth+22000*smooth2+16000*accel+5400*rapid+180000*grasp
        if not torch.isfinite(loss):raise ValueError('Nonfinite body rotation objective')
        loss.backward()
        opt.step()
        if k%50==0 or k==189:log('fit',step=k,image=float(pix.detach()),objective=float(loss.detach()))
    local=state()[1].detach().cpu().numpy()
    fitted=current.copy()
    fitted[ix]=local
    fitted=transition(current,fitted,gain)
    quat=lift(Rotation.from_matrix(fitted.reshape(-1,3,3)).as_quat().reshape(len(clock),len(UPPER),4))
    summary=json.loads((PARENT/'fit_summary.json').read_text('utf8'))
    summary['body_rotation_refit']=dict(parent=key,earlier_body=digest(OLD/'candidate.npz'),
        source_tracks=digest(WORK/'visible_flow'/'limb_tracks.npz'),intervals=source_intervals(gain>0,clock),
        method='Source image fit in local joint frames with coherent axial rotation and previous jump pose as prior.')
    source=json.loads((PARENT/'source.json').read_text('utf8'))
    source['single_programme_joint_trajectory']=summary
    write(OUT/'source.json',source);write(OUT/'fit_summary.json',summary)
    for name in ('candidate','trajectory'):
        with np.load(PARENT/(name+'.npz')) as z:packet=dict(z)
        np.testing.assert_array_equal(packet['csk_pose_ids'],UPPER)
        # Outside the affected intervals retain the original quaternion
        # samples exactly, with consistent sign through every transition.
        prior=packet['csk_pose_quat']
        quat[gain==0]=prior[gain==0]
        quat=lift(quat)
        packet['csk_pose_quat']=quat
        if name=='candidate':
            packet['source_evidence_sha256']=digest(OUT/'source.json')
            packet['body_rotation_fit_json']=json.dumps(summary['body_rotation_refit'])
        else:packet['candidate_sha256']=digest(OUT/'candidate.npz')
        tmp=OUT/(name+'.pending.npz')
        np.savez_compressed(tmp,**packet);tmp.replace(OUT/(name+'.npz'))
    for name in ('modes.npz','visible_observations.npz'):
        shutil.copy2(PARENT/name,OUT/name)
    log('saved',model=digest(OUT/'candidate.npz'))


if __name__=='__main__':
    fit()

