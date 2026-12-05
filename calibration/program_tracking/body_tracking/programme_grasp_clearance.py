"""Place a penetrating hand on the visible surface of a folded pose while preserving wrist orientation."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_anatomy import skin_assignment
from .programme_held_pose import place_chain, unit
from .programme_mass_height import synchronize_native_root
from .programme_seed import log, write_packet
from .programme_skin_interior import closed_faces
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion, quat_matrices


def exits(points,triangles,direction):
    """Translations along a common line that place the sampled hand past the occluding surface."""
    transverse=np.eye(3)[np.argmin(abs(direction))]
    u=unit(np.cross(direction,transverse))
    axes=np.column_stack((u,np.cross(direction,u),direction))
    q=points@axes
    v=triangles@axes
    low=q[:,:2].min(0)-.002
    high=q[:,:2].max(0)+.002
    v=v[((v[:,:,:2].max(1)>=low)&(v[:,:,:2].min(1)<=high)).all(1)]
    if not len(v):return []
    a=v[:,0];ab=v[:,1]-a;ac=v[:,2]-a;det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
    good=abs(det)>1.e-10
    if not good.any():return []
    a,ab,ac,det=a[good],ab[good],ac[good],det[good]
    along=[];opposite=[]
    for start in range(0,len(q),96):
        r=q[start:start+96,None]-a
        b=(r[:,:,0]*ac[:,1]-r[:,:,1]*ac[:,0])/det
        c=(r[:,:,1]*ab[:,0]-r[:,:,0]*ab[:,1])/det
        inside=(b>=0)&(c>=0)&(b+c<=1.)
        d=ab[:,2]*b+ac[:,2]*c-r[:,:,2]
        near=np.where(inside,d,np.inf).min(1)
        far=np.where(inside,d,-np.inf).max(1)
        hit=(near<.018)&(far>-.018)
        if hit.any():
            along.append(far[hit].max());opposite.append(near[hit].min())
    if not along:return []
    return [direction*(max(0,max(along))+.006),-direction*(max(0,-min(opposite))+.006)]


def route(reg,out,path,dest,window,donor,minimum_depth=.018):
    from scipy.ndimage import gaussian_filter1d
    model=ProgrammeMotion(path)
    p=model.packet
    rec,pts,_,cam=calibration(reg)
    guide=ProgrammeMotion(donor)
    np.testing.assert_array_equal(pts,p['pts'])
    ref=path.with_suffix('')
    cat=ResultCatalog(reg.parents[4],config=ref/'player/viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    bound=_sha256(path)
    if cat.variants[0]['parameter_sha256']!=bound:raise ValueError('Wrong hand clearance mesh')
    with np.load(ref/'surface_interior.npz') as z:
        if str(z['parameter_sha256'])!=bound:raise ValueError('Wrong hand clearance witnesses')
        fr,part,material,gap=z['frames'],z['part'],z['material'],z['gap']
    with np.load(SMPLX_MODEL) as z:
        tri=z['f'].astype(int)
        segment=skin_assignment(SimpleNamespace(weights=z['weights']))
    labels=np.array([0,1,2,0,1,2,0,3,4,0,3,4,0,0,0,5,6,7,6,7,8,9])[segment]
    groups=np.argmax(np.eye(10,dtype=np.int8)[labels[tri]].sum(1),axis=1)
    nb=seq.vertices.shape[1]
    target={k:closed_faces(tri[groups==k],nb) for k in (0,1,2,3,4,5,6,7)}
    active=np.flatnonzero((model.times>=window[0])&(model.times<=window[1]))
    data=model(model.times[active]);old=guide(model.times[active])
    root,world,j=data['joints'][:,0],data['rotations'],data['joints']
    local=quat_matrices(p['local_quaternion'][active])
    centre=cam.camera_centres(active)*cam.info['metres_per_scene_unit']
    offsets=np.zeros((len(active),2,3))
    for side in (0,1):
        hand=8+side
        vertex=np.unique(tri[groups==hand])
        for n,i in enumerate(active):
            subset=(fr==i)&(gap<-minimum_depth)&(part==hand).any(1)
            if not subset.any():continue
            xyz=np.asarray(seq.vertices[i],float)
            hand_points=xyz[vertex[::3]]
            ray=unit(j[n,20+side]-centre[n])
            shoulder=j[n,16+side]
            goal=old['joints'][n,20+side]-old['joints'][n,0]
            hint=world[n,0]@old['rotations'][n,0].T@goal+root[n]-j[n,20+side]
            opposite=part[subset]
            opponents=np.unique(opposite[opposite!=hand])
            opponents=[k for k in opponents if k in target]
            if not opponents:continue
            surfaces=[]
            for k in opponents:
                faces,loops=target[k]
                closed=np.vstack((xyz,*[xyz[v].mean(0) for v in loops]))
                surfaces.append(closed[faces])
            surface=np.concatenate(surfaces)
            nearest=surface.mean(1)
            hand_centre=np.median(hand_points,axis=0)
            selected=np.argsort(np.linalg.norm(nearest-hand_centre,axis=1))[:100]
            outward=unit(hand_centre-nearest[selected].mean(0))
            directions=[ray,outward,unit(ray+.55*outward),unit(ray-.55*outward)]
            if np.linalg.norm(hint)>.008:directions.append(unit(hint))
            candidates=[v for axis in directions for v in exits(hand_points,surface,axis) if np.linalg.norm(v)<.32]
            if not candidates:continue
            steps=np.asarray(candidates)
            distance=np.linalg.norm(steps,axis=1)
            image_motion=np.linalg.norm(steps-(steps@ray)[:,None]*ray,axis=1)
            a,b,c=16+side,18+side,20+side
            length=np.linalg.norm(p['rest'][a]-p['rest'][b])+np.linalg.norm(p['rest'][b]-p['rest'][c])
            reach=np.maximum(0,np.linalg.norm(j[n,c]+steps-shoulder,axis=1)-length)
            cost=distance+1.5*image_motion+4*reach+.22*np.linalg.norm(steps-hint.clip(-.10,.10),axis=1)
            offsets[n,side]=world[n,0].T@steps[np.argmin(cost)]
        fixed=np.flatnonzero(np.linalg.norm(offsets[:,side],axis=1)>0)
        if not len(fixed):continue
        # Expand a measured contact in the skater's frame, avoiding an isolated
        # wrist pulse and retaining the phase of the rotation.
        extended=offsets[:,side].copy()
        for n in range(len(active)):
            dist=abs(fixed-n)
            if dist.min()>8:continue
            nearest=fixed[dist.argmin()]
            extended[n]=offsets[nearest,side]*np.exp(-.5*((nearest-n)/3.1)**2)
        extended=gaussian_filter1d(extended,.95,axis=0)
        move=np.einsum('nij,nj->ni',world[:,0],extended)
        rows=np.flatnonzero(np.linalg.norm(move,axis=1)>1.e-5)
        batch=local[rows].copy()
        place_chain(p,root[rows],batch,(16+side,18+side,20+side),j[rows,20+side]+move[rows],
                    world[rows,20+side],j[rows,18+side]+.4*move[rows])
        local[rows]=batch
    q=p['local_quaternion'].copy()
    for bone in (16,17,18,19,20,21):
        original_rot=quat_matrices(q[active,bone])
        correction=Rotation.from_matrix(original_rot.swapaxes(-1,-2)@local[:,bone]).as_rotvec()
        # Even a smooth hand path can approach the straight-elbow IK
        # singularity. Smooth the change in the shoulder/elbow frame too.
        correction=gaussian_filter1d(correction,2.4,axis=0,mode='constant')
        edited=Rotation.from_matrix(original_rot@Rotation.from_rotvec(correction).as_matrix()).as_quat()
        sign=np.where((edited*q[active,bone]).sum(1)<0,-1.,1.)
        q[active,bone]=edited*sign[:,None]
    p['local_quaternion']=q
    original=p['pelvis_world_m'].copy()
    tangent=p['pelvis_velocity_offset_m_s'].copy()
    synchronize_native_root(p)
    outside=np.ones(len(pts),bool);outside[active]=False
    p['pelvis_world_m'][outside]=original[outside]
    p['pelvis_velocity_offset_m_s'][outside]=tangent[outside]
    p['grasp_clearance_reference_sha256']=bound
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as ph:
        write_packet(dest.with_name(dest.stem+'_phase.npz'),**dict(ph))
    log(out,'first_spin_hand_surface_clearance',path=str(dest),deep_hand_exposures=int(np.any(offsets,axis=2).sum()))

