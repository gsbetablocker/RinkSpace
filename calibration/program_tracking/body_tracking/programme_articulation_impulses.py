"""Remove isolated limb-twist reversals while following native knees and hands."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation, Slerp

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices


def impulse_frames(rot, threshold, step_limit):
    n = len(rot)
    step = rot[:-1].transpose(0,1,3,2)@rot[1:]
    axis = Rotation.from_matrix(step.reshape(-1,3,3)).as_rotvec().reshape(n-1,-1,3)
    acceleration = np.rad2deg(np.linalg.norm(np.diff(axis,axis=0),axis=2)).max(1)
    speed = np.rad2deg(np.linalg.norm(axis,axis=2)).max(1)
    return np.r_[False,acceleration>threshold,False] | np.r_[speed>step_limit,False] | np.r_[False,speed>step_limit]


def fit(reg, out, path, version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    doc, pts, shots, cam = calibration(reg)
    fn = ProgrammeMotion(path); p = fn.packet; root = p['pelvis_world_m']
    np.testing.assert_array_equal(pts,p['pts'])
    mat = quat_matrices(p['local_quaternion'])
    joints, world, gear, _ = evaluate_fk(root,mat,p,p['mount_local_m'])
    photo = []
    for name in shots:
        with np.load(out/'subject_review'/(name+'_limbs.npz')) as src:
            if str(src['source_sha256'])!=doc['source']['sha256']:raise ValueError('Wrong limb source')
            np.testing.assert_array_equal(src['pts'],pts[len(photo):len(photo)+len(src['pts'])])
            photo.extend(src['whole'])
    photo=np.nan_to_num(np.asarray(photo));scale=cam.info['metres_per_scene_unit']
    result=p['local_quaternion'].copy();edits=[]

    def T(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-8)
    def angular(rot, strength):
        step=rot[:-1].transpose(-1,-2)@rot[1:]
        return (torch.diff(step,dim=0).square().sum((-1,-2))*strength[1:-1]).mean()

    for hand in (False,True):
        for s in (0,1):
            if hand:
                elbow,wrist=18+s,20+s;bones=[elbow,wrist]
                bad=impulse_frames(mat[:,[wrist]],65,65)
            else:
                hip,knee,ankle=1+s,4+s,7+s;bones=[hip,knee,ankle]
                bad=impulse_frames(mat[:,bones],42,60)
            for name in shots:
                ii=np.flatnonzero((cam.shot_ids==name)&(maximum_filter1d(bad.astype(int),29)>0))
                for ix in np.split(ii,np.flatnonzero(np.diff(ii)>1)+1):
                    if len(ix)<5 or not bad[ix].any():continue
                    n=len(ix);edge=np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])/8,0,1)
                    gain=T(edge**3*(10-15*edge+6*edge**2));optical=T(np.ones(n))
                    ctrl=torch.nn.Parameter(T(np.zeros((n,4 if hand else 3))))
                    if hand:
                        # Four fingers give a palm plane at each exposure.
                        # Collinear / foreshortened fingers cannot by themselves
                        # select a 180-degree flip about the forearm.
                        finger=np.array([25,26,28,29,31,32,34,35,37,38])+15*s
                        marks=np.array([5,6,9,10,17,18,13,14,1,2])+91+21*s
                        pixels=photo[ix][:,marks];observed_wrist=photo[ix,91+21*s]
                        base_uv,J=cam.with_jacobian(joints[ix][:,finger]/scale,ix)
                        wrist_uv=cam.project(joints[ix,wrist,None]/scale,ix)
                        current=T(base_uv-wrist_uv)
                        target=T(pixels[:,:,:2]-observed_wrist[:,None,:2])
                        trust=T(np.clip((np.minimum(pixels[:,:,2],observed_wrist[:,None,2])-1.65)/2,0,1))
                        relative=T(np.einsum('nji,nkj->nki',world[ix,wrist],joints[ix][:,finger]-joints[ix,wrist,None]))
                        original=T(joints[ix][:,finger]-joints[ix,wrist,None]);J=T(J/scale)
                        keep=~(maximum_filter1d(bad[ix].astype(int),3)>0);keep[[0,-1]]=True
                        seed=T(Slerp(ix[keep],Rotation.from_matrix(world[ix[keep],wrist]))(ix).as_matrix())
                        elbow0=T(world[ix,elbow]);parent=T(world[ix,16+s]).transpose(1,2)
                        arm_axis=T(unit(p['rest'][wrist]-p['rest'][elbow]))
                        def state():
                            d=gain[:,None]*ctrl
                            e=elbow0@axis_angle_to_matrix(d[:,:1]*arm_axis)
                            w=seed@axis_angle_to_matrix(d[:,1:])
                            loc=torch.stack((parent@e,e.transpose(1,2)@w),1)
                            dv=(w[:,None]@relative[:,:,:,None]).squeeze(-1)-original
                            uv=current+(J@dv[:,:,:,None]).squeeze(-1)
                            error=(uv-target).square().sum(-1)
                            loss=(trust*(torch.sqrt(1+error/5.5**2)-1)).sum()/trust.sum().clamp_min(1)
                            loss+=.8*angular(w,optical)/.075**2+.7*angular(loc[:,1],optical)/.085**2
                            loss+=.5*angular(loc[:,0],optical)/.090**2+.06*d.square().mean()/.35**2
                            return loc,loss
                    else:
                        h=T(world[ix,hip]);k=T(world[ix,knee]);foot=T(world[ix,ankle])
                        parent=T(world[ix,0]).transpose(1,2)
                        axis=T(unit(joints[ix,ankle]-joints[ix,hip]))
                        femur=T(unit(p['rest'][knee]-p['rest'][hip]))
                        tibia=T(unit(p['rest'][ankle]-p['rest'][knee]))
                        arm=T(joints[ix,knee]-joints[ix,hip]);raw=photo[ix,13+s]
                        uv,J=cam.with_jacobian(joints[ix,knee,None]/scale,ix)
                        cur=T(uv[:,0]);J=T(J[:,0]/scale);target=T(raw[:,:2])
                        trust=T(np.clip((raw[:,2]-2.1)/2,0,1)/(1+(np.linalg.norm(uv[:,0]-raw[:,:2],axis=1)/24)**4))
                        def state():
                            d=gain[:,None]*ctrl
                            pole=axis_angle_to_matrix(d[:,0:1]*axis)
                            thigh=pole@h@axis_angle_to_matrix(d[:,1:2]*femur)
                            shin=pole@k@axis_angle_to_matrix(d[:,2:3]*tibia)
                            loc=torch.stack((parent@thigh,thigh.transpose(1,2)@shin,shin.transpose(1,2)@foot),1)
                            delta=(pole@arm[:,:,None]).squeeze(-1)-arm
                            dp=(J@delta[:,:,None]).squeeze(-1)
                            err=(cur+dp-target).square().sum(1)
                            loss=(trust*(torch.sqrt(1+err/4.5**2)-1)).mean()
                            loss+=1.3*(torch.sqrt(1+dp.square().sum(1)/3**2)-1).mean()
                            loss+=.22*(delta.square().sum(1)/.022**2).mean()
                            for b,sigma in enumerate((.075,.095,.092)):loss+=.85*angular(loc[:,b],optical)/sigma**2
                            # A shaped knee bends primarily about its local x axis.
                            bend=torch.atan2(loc[:,1,2,1],loc[:,1,1,1])
                            loss+=2*(torch.relu(.98-loc[:,1,0,0]).square()/.04**2).mean()
                            loss+=4*(torch.relu(-.035-bend).square()/.06**2).mean()
                            loss+=.10*d.square().mean()/.25**2
                            return loc,loss
                    opt=torch.optim.Adam([ctrl],lr=.024)
                    for step in range(210):
                        loc,loss=state();opt.zero_grad();loss.backward();opt.step()
                        if step in (105,165,193):opt.param_groups[0]['lr']*=.45
                    with torch.no_grad():loc,_=state()
                    rows=ix[1:-1];qr=make_quat(loc.cpu().numpy()[1:-1]);old=result[np.ix_(rows,bones)]
                    result[np.ix_(rows,bones)]=np.where((qr*old).sum(2,keepdims=True)<0,-qr,qr)
                    edits.append(dict(shot=str(name),side=s,hand=hand,t=[float(fn.times[rows[0]]),float(fn.times[rows[-1]])]))
    sign=np.where((result[1:]*result[:-1]).sum(-1)<0,-1.,1.)
    result[1:]*=np.cumprod(sign,axis=0)[:,:,None]
    corrected=evaluate_fk(root,quat_matrices(result),p,p['mount_local_m'])
    np.testing.assert_allclose(corrected[2],gear,atol=2e-6,rtol=0)
    np.testing.assert_allclose(corrected[0][:,[7,8,20,21]],joints[:,[7,8,20,21]],atol=2e-6,rtol=0)
    dest=path.parent/(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=result))
    with np.load(path.parent/(path.stem+'_phase.npz')) as z:write_packet(dest.parent/(version+'_phase.npz'),**dict(z))
    log(out,'anatomical_twist_with_native_limbs',parent=_sha256(path),sections=edits,path=str(dest))
    return dest,edits


def review(reg, reference, candidate, reads):
    """Compare angular motion and the shoe projection on the photographed actions."""
    import json
    from .programme_world_player import dump

    doc, pts, _, camera = calibration(reg)
    notes = json.loads(reads.read_text(encoding='utf8'))
    before, after = ProgrammeMotion(reference), ProgrammeMotion(candidate)
    for motion in (before, after):
        np.testing.assert_array_equal(pts, motion.packet['pts'])
        np.testing.assert_array_equal(notes['time_base'], motion.packet['time_base'])
        if notes['source_sha256'] != str(motion.packet['source_sha256']) or notes['source_sha256'] != doc['source']['sha256']:
            raise ValueError('Different source for the action review')
    def degrees_per_exposure(rotation):
        difference = rotation[:-1].swapaxes(-1,-2) @ rotation[1:]
        angles = Rotation.from_matrix(difference.reshape(-1,3,3)).magnitude()
        return np.rad2deg(angles).reshape(difference.shape[:-2])

    windows = []
    for row in notes['windows']:
        side = int(row['limb'].startswith('right'))
        hand = row['limb'].endswith('hand')
        bones = [20+side] if hand else [1+side,4+side,7+side]
        lo, hi = row['range']
        ids = np.flatnonzero((pts >= round(lo*12800)) & (pts <= round(hi*12800)))
        if len(ids) < 2 or not np.all(camera.shot_ids[ids] == row['shot']):
            raise ValueError('Action review extends outside its source shot')
        result = dict(row, frames=len(ids))
        skates = []
        projected = []
        for label, fn in [('before',before),('after',after)]:
            times = fn.times[ids]
            state = fn(times)
            angles = degrees_per_exposure(quat_matrices(fn.packet['local_quaternion'][ids][:,bones]))
            world_angles = degrees_per_exposure(state['rotations'][:,bones])
            peak = np.unravel_index(angles.argmax(), angles.shape)
            result[label] = dict(max_local_step_deg=float(angles[peak]), joint=bones[peak[1]],
                                 source_s=float(times[peak[0]]), max_world_step_deg=float(world_angles.max()))
            if hand:
                result[label]['world_step_by_source'] = [[float(t),float(a)] for t,a in zip(times[:-1],world_angles[:,0])]
            stations = state['skates'][:,:,3:,:].reshape(len(ids),6,3)
            projected.append(camera.project(stations / camera.info['metres_per_scene_unit'],ids))
            subframe_times = np.linspace(times[0],times[-1],4*(len(times)-1)+1)
            skates.append(fn(subframe_times)['skates'][:,:,3:])
        result['maximum_change_blade_projection_px'] = float(np.linalg.norm(projected[1]-projected[0],axis=-1).max())
        result['maximum_blade_change_sampled_every_5ms_m'] = float(np.linalg.norm(skates[1]-skates[0],axis=-1).max())
        windows.append(result)
    report = dict(source_sha256=notes['source_sha256'],parameter_sha256=_sha256(candidate),
                  reference_sha256=_sha256(reference),reads_sha256=_sha256(reads),windows=windows)
    dump(candidate.with_suffix('')/'native_articulation.json',report)
    return report
