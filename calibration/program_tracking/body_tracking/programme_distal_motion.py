"""Fit the jaw opening and articulated fingers on the same native clock as the body."""
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_ice_brush import surface
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices, with_local_quaternions


def lip_visibility(photo, facing):
    """Conservative detector support; no partial/offscreen/back-facing face as a read."""
    f=photo[:,23:91]; points=f[:,[36,45,48,54,61,62,63,67,66,65]]
    good=(np.isfinite(points).all((1,2)) & (points[:,:,2].min(1)>1.4)
          & (points[:,:,:2]>[1,1]).all((1,2)) & (points[:,:,:2]<[1918,1078]).all((1,2)))
    span=np.linalg.norm(f[:,36,:2]-f[:,45,:2],axis=1)
    width=np.linalg.norm(f[:,48,:2]-f[:,54,:2],axis=1)
    return good & (np.asarray(facing)>.30) & (span>13) & (width>.30*span) & (width<1.15*span)


def shot_jaw(seconds,shots,total,w,allowed):
    """Pool native measurements in actual seconds, never across a camera boundary."""
    t=np.asarray(seconds); shots=np.asarray(shots); direct=np.asarray(allowed,bool) & (w>.3)
    if np.any(np.diff(t)<=0) or not (shots.shape==t.shape==w.shape==total.shape==direct.shape):
        raise ValueError('Invalid lip measurement clock')
    num=np.where(direct,total,0.); den=np.where(direct,w,0.)
    angle=np.full(len(t),.085); support=np.zeros(len(t)); sigma=.053
    edges=np.r_[0,np.flatnonzero(shots[1:]!=shots[:-1])+1,len(t)]
    for a,b in zip(edges[:-1],edges[1:]):
        for i in range(a,b):
            lo,hi=np.searchsorted(t,[t[i]-4*sigma,t[i]+4*sigma],side='left'); sl=slice(max(a,lo),min(b,hi))
            g=np.exp(-.5*((t[sl]-t[i])/sigma)**2); g/=g.sum()
            support[i]=g @ den[sl]; angle[i]=(g @ num[sl]+.11*.085)/(support[i]+.11)
    return angle,np.where(direct,'visible',np.where(support>0,'temporal','prior')),support


def jaw_opening(packet, local, camera, photo,*,measure_current=False, return_terms=False):
    # Static SMPL-X facial landmarks correspond to the 51 inner landmarks
    # of the 68-point face; the remaining 17 mark the view-dependent contour.
    upper=np.array([61,62,63]);lower=np.array([67,66,65])
    face=np.r_[upper,lower]
    with np.load(SMPLX_MODEL) as model:
        faces=model['f'][model['lmk_faces_idx'][face-17]]
        bary=model['lmk_bary_coords'][face-17]
        ids,tri=np.unique(faces,return_inverse=True)
        shape=model['v_template'][ids]+model['shapedirs'][ids,:,:10]@packet['betas']
        material=(shape,model['weights'][ids],model['posedirs'][ids].reshape(-1,486).T,0,[])
    scale=camera.info['metres_per_scene_unit']
    aperture=[];raw=photo[:,23+face]; landmarks=[]; neutral_uv=[]
    for angle in ((0.,.28,None) if measure_current else (0.,.28)):
        blocks=[]
        for a in range(0,len(local),160):
            ix=np.arange(a,min(len(local),a+160));r=local[ix].copy()
            if angle is not None:r[:,22]=Rotation.from_rotvec([angle,0,0]).as_matrix()
            j,R,_,_=evaluate_fk(packet['pelvis_world_m'][ix],r,packet,packet['mount_local_m'])
            mesh=surface({'joints':j,'rotations':R},packet,material)
            xyz=(mesh[:,tri.reshape(-1,3)]*bary[None,:,:,None]).sum(2)
            uv=camera.project(xyz/scale,ix)
            if return_terms and angle is None:landmarks.append(uv)
            if return_terms and angle==0.:neutral_uv.append(uv)
            blocks.extend(uv[:,3:]-uv[:,:3])
        aperture.append(np.array(blocks))
    direction=(aperture[1]-aperture[0])/.28
    image=np.nan_to_num(raw[:,3:,:2]-raw[:,:3,:2]);residual=image-aperture[0]
    response=(direction**2).sum(2)
    radius=np.linalg.norm(np.nan_to_num(photo[:,23+36,:2]-photo[:,23+45,:2]),axis=1)
    conf=np.nan_to_num(np.minimum(raw[:,:3,2],raw[:,3:,2]))
    weights=np.clip((conf-1.4)/1.7,0,1)*(radius[:,None]>13)*(response>18)
    values=(residual*direction).sum(2)/response.clip(2)
    weights/=1+(np.linalg.norm(residual-direction*values[:,:,None],axis=2)/3.5)**4
    # Use local observations on either side of a blurred exposure. A small
    # prior maintains a relaxed jaw when the original contains no face detail.
    w=weights.sum(1);total=(weights*np.clip(values,0,.58)).sum(1)
    if return_terms:
        if not measure_current:raise ValueError('Current rendered face required for observations and controls')
        return dict(weight=w,total=total,observed=image,neutral=aperture[0],current=aperture[-1],uv=np.concatenate(landmarks),neutral_uv=np.concatenate(neutral_uv))
    num=gaussian_filter1d(total,2.65,mode='nearest');den=gaussian_filter1d(w,2.65,mode='nearest')
    angle=(num+.085*.11)/(den+.11)
    if measure_current:return w,np.linalg.norm(image-aperture[2],axis=2).mean(1)
    return angle,w


def filmed_face_observations(reg,out,motion,*,reservation=None):
    record,clock,names,camera=calibration(reg);p=motion.packet
    if str(p['source_sha256'])!=record['source']['sha256'] or str(p['camera_sha256'])!=record['camera']['sha256']:
        raise ValueError('Lip measurements require the registered original and camera')
    np.testing.assert_array_equal(clock,p['pts'])
    excluded=np.zeros(len(clock),bool)
    if reservation is not None:
        from .quality_leg import reserved_mask
        if reservation['source_sha256']!=record['source']['sha256'] or not np.array_equal(p['time_base'],reservation['time_base']):
            raise ValueError('Different protected source clock')
        excluded=reserved_mask(clock,camera.shot_ids,reservation)
    photo=[];hashes=[]
    for name in names:
        file=out/'subject_review'/(name+'_limbs.npz')
        with np.load(file) as z:
            if str(z['source_sha256'])!=record['source']['sha256']:raise ValueError('Different original for a lip track')
            np.testing.assert_array_equal(z['pts'],clock[camera.shot_ids==name])
            block=z['whole'];block[excluded[camera.shot_ids==name]]=np.nan
            photo.append(block);hashes.append(_sha256(file))
    if 'jaw_photo_sha256' in p:np.testing.assert_array_equal(hashes,p['jaw_photo_sha256'])
    photo=np.concatenate(photo)
    from .programme_film_articulation import face_points,facial_material
    material=facial_material(p)
    for start in range(0,len(clock),256):
        ix=np.arange(start,min(len(clock),start+256))
        face=face_points(motion(motion.times[ix]),p,material)
        nose=camera.project(face[:,:1]/camera.info['metres_per_scene_unit'],ix)[:,0]
        span=np.linalg.norm(photo[ix,23+36,:2]-photo[ix,23+45,:2],axis=1)
        near=np.linalg.norm(nose-photo[ix,0,:2],axis=1)<1.1*span+14.
        photo[ix[~near],23:91,2]=0.
    return camera,photo,hashes


def fit_filmed_jaw(reg,out,path,version):
    """Fit only the jaw using the inner lips of the filmed skater."""
    motion=ProgrammeMotion(path);p=motion.packet
    camera,photo,hashes=filmed_face_observations(reg,out,motion)
    q=p['local_quaternion'].copy()
    angle,confidence=jaw_opening(p,quat_matrices(q),camera,photo)
    q[:,22]=Rotation.from_rotvec(np.column_stack((angle,np.zeros((len(angle),2))))).as_quat()
    edit=with_local_quaternions(p,q,jaw_photo_sha256=hashes,jaw_photo_parent_sha256=_sha256(path))
    if 22 in p['mass_ids'] and 'mass_plane_position_m' in p:
        from .programme_mass_height import synchronize_native_root
        synchronize_native_root(edit)
    dest=path.with_name(version+'.npz');write_packet(dest,**edit)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'native_lip_opening',path=str(dest),face_exposures=int((confidence>.3).sum()),
        peak_opening_deg=float(np.rad2deg(angle).max()))
    return dest


def review_filmed_jaw(reg,out,path):
    from .programme_world_review import distribution
    from .programme_world_player import dump
    motion=ProgrammeMotion(path);p=motion.packet
    camera,photo,hashes=filmed_face_observations(reg,out,motion)
    R=quat_matrices(p['local_quaternion'])
    w,error=jaw_opening(p,R,camera,photo,measure_current=True)
    axis=Rotation.from_matrix(R[:,22]).as_rotvec()
    summary=dict(source_sha256=str(p['source_sha256']),camera_sha256=str(p['camera_sha256']),
                 parameter_sha256=_sha256(path),photo_sha256=hashes,visible_lip_gap_error_px=distribution(error[w>.3]),
                 native_visible_exposures=int((w>.3).sum()),native_frames=len(w),
                 opening_deg=distribution(np.rad2deg(axis[:,0])),
                 out_of_hinge_plane_deg=distribution(np.rad2deg(np.linalg.norm(axis[:,1:],axis=1))))
    folder=path.with_suffix('');folder.mkdir(exist_ok=True);dump(folder/'filmed_jaw_review.json',summary)
    return summary


def fit(reg,out,path,evidence,brush_files,version):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from smplx.vertex_ids import vertex_ids

    def T(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
    motion=ProgrammeMotion(path);p=motion.packet
    rec,clock,_,camera=calibration(reg);scale=camera.info['metres_per_scene_unit']
    with np.load(evidence) as z:
        if str(z['source_sha256'])!=rec['source']['sha256'] or _sha256(evidence)!=str(p['photo_motion_evidence_sha256']):
            raise ValueError('Hands and face require the registered native image evidence')
        np.testing.assert_array_equal(clock,z['pts']);np.testing.assert_array_equal(clock,p['pts'])
        photo=z['photo']
    if str(p['camera_sha256'])!=rec['camera']['sha256']:raise ValueError('Different camera for distal observations')
    q=p['local_quaternion'];local=quat_matrices(q);n=len(clock)
    joints,world,_,_=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m'])
    names=['index','middle','pinky','ring','thumb'];ids=np.arange(25,55).reshape(10,3)
    wrist=np.repeat([20,21],5);first=np.tile([96,100,108,104,92],2)+np.repeat([0,21],5)
    marks=photo[:,first[:,None]+np.arange(4)]
    wrist_photo=photo[:,np.repeat([91,112],5)]
    tip_ids=[vertex_ids['smplx'][s+k] for s in ('l','r') for k in names]
    with np.load(SMPLX_MODEL) as shape:
        tip=shape['v_template'][tip_ids]+shape['shapedirs'][tip_ids,:,:10]@p['betas']
    offsets=np.diff(np.concatenate((p['rest'][ids],tip[:,None]),axis=1),axis=1)
    tip0=joints[:,ids[:,2]]+(world[:,ids[:,2]]@(tip-p['rest'][ids[:,2]])[:,:,None])[...,0]
    xyz=np.concatenate((joints[:,ids],tip0[:,:,None]),axis=2)
    uv=[];jac=[];wrist_uv=[]
    for a in range(0,n,160):
        ix=np.arange(a,min(n,a+160))
        u,j=camera.with_jacobian(xyz[ix].reshape(len(ix),40,3)/scale,ix)
        uv.extend(u.reshape(-1,10,4,2));jac.extend(j.reshape(-1,10,4,2,3)/scale)
        wrist_uv.extend(camera.project(joints[ix][:,wrist]/scale,ix))
    uv=np.asarray(uv);wrist_uv=np.asarray(wrist_uv)
    werror=np.linalg.norm(wrist_photo[:,:,:2]-wrist_uv,axis=-1)
    joint_obs=np.nan_to_num(marks[...,:2]-wrist_photo[:,:,None,:2])+wrist_uv[:,:,None]
    confidence=np.nan_to_num(np.minimum(marks[...,2],wrist_photo[:,:,None,2]))
    confidence=np.clip((confidence-1.4)/1.8,0,1)/(1+(np.nan_to_num(werror,nan=1000)/23)**4)[:,:,None]
    confidence/=1+(np.linalg.norm(joint_obs-uv,axis=-1)/22.)**4
    smooth=gaussian_filter1d(q[:,25:],1.9,axis=0,mode='nearest')
    smooth/=np.linalg.norm(smooth,axis=-1,keepdims=True)
    seed=T(quat_matrices(smooth).reshape(n,10,3,3,3));delta=torch.nn.Parameter(torch.zeros((n,10,3,3),device='cuda'))
    base=T(xyz);cam0=T(uv);jac=T(np.asarray(jac));target=T(joint_obs);weight=T(confidence)
    pivot=T(joints[:,ids[:,0]]);parent=T(world[:,wrist]);off=T(offsets)
    floor=np.zeros((n,10))
    for file in brush_files:
        doc=json.loads(file.read_text(encoding='utf8'))
        if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Invalid original for fingertip brush')
        a,b=doc['hand_on_ice_s'];s=('left','right').index(doc['hand'])
        floor[:,s*5:s*5+5]=np.maximum(floor[:,s*5:s*5+5],np.clip((.12-np.maximum(a-motion.times,motion.times-b))/.12,0,1)[:,None])
    ground=T(floor.reshape(n,2,5).max(2))
    pad0=np.min(xyz[:,:,-1,2].reshape(n,2,5),axis=2)
    pad=T(gaussian_filter1d(pad0,1.35,axis=0,mode='nearest'))
    def state():
        d=torch.cat((delta[:1],delta,delta[-1:]))
        loc=seed@axis_angle_to_matrix((d[:-2]+2*d[1:-1]+d[2:])/4)
        pos=pivot;rot=parent;nodes=[pos]
        for k in range(3):
            rot=rot@loc[:,:,k];pos=pos+(rot@off[:,k,:,None])[...,0];nodes.append(pos)
        nodes=torch.stack(nodes,2)
        pixels=cam0+(jac@(nodes-base)[...,None])[...,0]
        return loc,nodes,pixels
    opt=torch.optim.Adam([delta],lr=.009)
    for it in range(260):
        loc,nodes,pixels=state();diff=(pixels-target).square().sum(-1)
        loss=((torch.sqrt(1+diff/3.3**2)-1)*weight).sum()/weight.sum().clamp_min(1)
        step=loc[:-1].transpose(-1,-2)@loc[1:]
        acc=(step[1:]-step[:-1]).square().sum((-2,-1))
        loss+=.42*(acc/(9*.032**2)).mean()+.45*(delta/.26).square().mean()
        loss+=.12*(torch.relu(acc.flatten(1).amax(1)-2*.11**2)/(2*.11**2)).square().mean()
        low=nodes[:,:,-1,2].reshape(n,2,5).amin(2)
        loss+=.65*((low-pad).square()*ground).sum()/(.0025**2*ground.sum().clamp_min(1))
        opt.zero_grad();loss.backward();opt.step()
        if it in (100,180,224):opt.param_groups[0]['lr']*=.48
    with torch.no_grad():l,nodes,pixels=state();local[:,25:]=l.cpu().numpy().reshape(n,30,3,3)
    jaw,w=jaw_opening(p,local,camera,photo)
    local[:,22]=Rotation.from_rotvec(np.c_[jaw,np.zeros((n,2))]).as_matrix()
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=make_quat(local),distal_parent_sha256=_sha256(path),
                             distal_photo_sha256=_sha256(evidence),distal_brush_sha256=[_sha256(f) for f in brush_files]))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'native_face_and_finger_articulation',parameter_sha256=_sha256(dest),frames=n,
        finger_observations=int((confidence>.3).sum()),face_exposures=int((w>.3).sum()),
        peak_jaw_opening_degrees=float(np.degrees(jaw).max()))
    return dest


def review(reg,path,evidence):
    from .programme_world_review import distribution
    motion=ProgrammeMotion(path);p=motion.packet
    rec,clock,_,camera=calibration(reg)
    with np.load(evidence) as z:
        np.testing.assert_array_equal(z['pts'],clock);np.testing.assert_array_equal(clock,p['pts'])
        if (str(z['source_sha256'])!=rec['source']['sha256'] or str(p['camera_sha256'])!=rec['camera']['sha256']
                or ('distal_photo_sha256' in p and str(p['distal_photo_sha256'])!=_sha256(evidence))):
            raise ValueError('Different source, camera or landmarks for distal review')
        photo=z['photo']
    R=quat_matrices(p['local_quaternion']);step=R[:-1].swapaxes(-1,-2)@R[1:]
    velocity=np.rad2deg(Rotation.from_matrix(step.reshape(-1,3,3)).as_rotvec().reshape(len(step),55,3))
    change=np.linalg.norm(np.diff(velocity,axis=0),axis=2);sections={}
    for name,indices in [('all',np.arange(55)),('body',np.arange(22)),('jaw',[22]),('fingers',np.arange(25,55))]:
        tail=change[:,indices].max(1);i=tail.argmax()
        sections[name]=dict(velocity_change_deg_per_exposure=distribution(tail),worst_s=float(motion.times[i+1]),
                            worst_joint=int(indices[change[i,indices].argmax()]),exposures_over_20=int((tail>20).sum()))
    w,residual=jaw_opening(p,R,camera,photo,measure_current=True)
    first=np.tile([96,100,108,104,92],2)+np.repeat([0,21],5)
    fields=(first[:,None]+np.arange(3)).ravel();wrists=np.repeat([20,21],15)
    hand_root=photo[:,np.repeat([91,112],15)];observed=photo[:,fields]
    distance=[];scale=camera.info['metres_per_scene_unit']
    for k in range(0,len(clock),160):
        ix=np.arange(k,min(len(clock),k+160));j=motion(motion.times[ix])['joints']
        uv=camera.project(j/scale,ix);rw=uv[:,wrists]
        good=(np.minimum(hand_root[ix,:,2],observed[ix,:,2])>2)&(np.linalg.norm(hand_root[ix,:,:2]-rw,axis=2)<25)
        delta=uv[:,25:]-rw-(observed[ix,:,:2]-hand_root[ix,:,:2])
        distance.extend(np.linalg.norm(delta,axis=2)[good].tolist())
    result=dict(source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(path),evidence_sha256=_sha256(evidence),
                local_joint_rates=sections,visible_lip_aperture_vector_error_px=distribution(residual[w>.3]),
                visible_finger_offsets_from_wrist_px=distribution(distance))
    (path.with_suffix('')/'distal_motion_review.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result
