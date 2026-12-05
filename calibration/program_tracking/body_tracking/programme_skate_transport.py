"""Resolve ambiguous axial leg twist and impulsive rigid-skate motion on native timestamps."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation,Slerp

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log,write_packet
from .programme_world_fit import calibration
from .programme_world_ik import unit,planted_leg
from .programme_world_motion import ProgrammeMotion,quat_matrices,make_quat,evaluate_fk
from .programme_world_player import equipment


def source_ankles(out,clock,shot_ids):
    rotations=np.empty((len(clock),2,3,3))
    for shot in dict.fromkeys(shot_ids):
        ix=np.flatnonzero(shot_ids==shot)
        with np.load(out/shot/'camera_prior.npz') as z:
            ticks=z['source_pts'];pose=z['body_pose'].reshape(-1,21,3)
        if len(ticks)!=len(pose) or ticks[0]!=clock[ix[0]] or np.any(np.diff(ticks)<=0) or not np.isin(ticks,clock[ix]).all():
            raise ValueError('Subject image prior and source exposures differ')
        for s in (0,1):
            samples=Rotation.from_rotvec(pose[:,6+s])
            rotations[ix,s]=Slerp(ticks,samples)(np.clip(clock[ix],ticks[0],ticks[-1])).as_matrix()
    return rotations


def choose_twist(camera,scale,joints,world,prior,s,weight):
    """Rotate the knee about the hip–ankle line while keeping the entire photographed boot fixed."""
    h,k,a=1+s,4+s,7+s;line=unit(joints[:,a]-joints[:,h]);n=len(line)
    grid=np.deg2rad(np.arange(-168,169,4));steps=len(grid);cost=np.empty((n,steps))
    source_knee=camera.project(joints[:,k,None]/scale,np.arange(n))[:,0]
    original=world[:,k].transpose(0,2,1)@world[:,a]
    gap=Rotation.from_matrix(prior.transpose(0,2,1)@original).magnitude()
    for start in range(0,n,120):
        ix=np.arange(start,min(start+120,n))
        turns=Rotation.from_rotvec((line[ix,None]*grid[None,:,None]).reshape(-1,3)).as_matrix().reshape(-1,steps,3,3)
        relative=joints[ix,k]-joints[ix,h]
        points=joints[ix,h,None]+(turns@relative[:,None,:,None])[...,0]
        uv=camera.project(points/scale,ix);pixels=np.linalg.norm(uv-source_knee[ix,None],axis=2)
        changed=(turns@world[ix,k,None]).transpose(0,1,3,2)@world[ix,a,None]
        error=Rotation.from_matrix((prior[ix,None].transpose(0,1,3,2)@changed).reshape(-1,3,3)).magnitude().reshape(-1,steps)
        active=weight[ix,None]*np.clip((gap[ix,None]-.54)/.65,0,1)
        cost[ix]=active*((error/.58)**2+1.3*(np.maximum(error-1.13,0)/.39)**2)
        cost[ix]+=(np.sqrt(1+(pixels/5.)**2)-1)*1.2+.20*(np.linalg.norm(points-joints[ix,k,None],axis=2)/.055)**2
        cost[ix]+=(.075+8*(1-active))*(grid[None]/.7)**2
    transition=5.5*np.angle(np.exp(1j*(grid[:,None]-grid)))**2
    best=cost[0];trail=np.empty((n,steps),np.int16)
    for i in range(1,n):
        table=best[:,None]+transition;trail[i]=table.argmin(0);best=table.min(0)+cost[i]
    path=np.empty(n,int);path[-1]=best.argmin()
    for i in range(n-1,0,-1):path[i-1]=trail[i,path[i]]
    return Rotation.from_rotvec(line*(gaussian_filter1d(np.unwrap(grid[path]),1.1)*weight)[:,None]).as_matrix()


def averaged_orientation(rotations,sigma):
    q=make_quat(rotations);mean=gaussian_filter1d(q,sigma,axis=0,mode='nearest')
    return quat_matrices(unit(mean))


def blend(a,b,weight):
    relative=Rotation.from_matrix(a.transpose(0,2,1)@b).as_rotvec()
    return a@Rotation.from_rotvec(weight[:,None]*relative).as_matrix()


def observed_skates(times, observations, source_sha):
    """Weight of a photographed skate transform, with a short transition at each boundary."""
    weights = np.zeros((len(times), 2))
    for file in observations:
        reads = json.loads(file.read_text(encoding='utf8'))
        if reads['source_sha256'] != source_sha:
            raise ValueError('Photographed skating edges belong to a different source')
        for region in reads.get('regions', []):
            start, end = region['range']
            for side, name in enumerate(('left', 'right')):
                if any(r['role'] == 'fit' and r['material'] in (name+'_rail', name+'_boot')
                       for r in region['rows']):
                    window = ease((times-start+.14)/.14)*ease((end+.14-times)/.14)
                    weights[:, side] = np.maximum(weights[:, side], window)
        for row in reads.get('samples', []) + reads.get('full_fit', []):
            if row['role'] == 'fit':
                centre = row['pts'] * reads['time_base'][0] / reads['time_base'][1]
                side = ('left','right').index(row['foot'])
                weights[:,side] = np.maximum(weights[:,side], ease((.25-abs(times-centre))/.15))
    return weights


def fit(reg,out,path,earlier,version,*,observations=()):
    record,pts,_,cam=calibration(reg);m=ProgrammeMotion(path);p=m.packet
    early=ProgrammeMotion(earlier)
    for mk in (m,early):
        np.testing.assert_array_equal(pts,mk.packet['pts'])
        if str(mk.packet['source_sha256'])!=record['source']['sha256'] or str(mk.packet['camera_sha256'])!=record['camera']['sha256']:
            raise ValueError('Source material and trajectory differ')
    root=p['pelvis_world_m'];local=quat_matrices(p['local_quaternion']);t=m.times
    # The photographed finishing right knee supports the sliding body. Keep
    # that measured folding plane during the descent and the last close-up.
    protected=ease((t-195.72)/.18)
    early_pose=quat_matrices(early.packet['local_quaternion'][:,[2,5,8]])
    for k,bone in enumerate([2,5,8]):local[:,bone]=blend(local[:,bone],early_pose[:,k],protected)
    j,G,geo,_=evaluate_fk(root,local,p,p['mount_local_m'])
    scale=cam.info['metres_per_scene_unit'];ref=source_ankles(out,pts,cam.shot_ids)
    active=ease((t-29.86)/.18)*(1-ease((t-195.60)/.18))
    # In the established glides, nearby steel fragments have resolved the projected heading.
    # In the rest of the programme the axial change still preserves every native skate material.
    for s in (0,1):
        h,k,a=1+s,4+s,7+s
        turn=choose_twist(cam,scale,j,G,ref[:,s],s,active)
        local[:,h]=G[:,0].transpose(0,2,1)@turn@G[:,h]
        local[:,a]=(turn@G[:,k]).transpose(0,2,1)@G[:,a]
    j,G,gear,_=evaluate_fk(root,local,p,p['mount_local_m'])
    np.testing.assert_allclose(gear,geo,rtol=0,atol=3e-8)
    fitted=local.copy();shoes=equipment(p)
    protected_skates=observed_skates(t,observations,record['source']['sha256'])
    for s in (0,1):
        h,k,a=1+s,4+s,7+s
        adjust=active*(1-protected_skates[:,s])
        # Resolve the finest variations in the rider's ankle frame before
        # smoothing the measured rigid transform in world metre coordinates.
        world=G[:,a];prior=ref[:,s];relative=local[:,a]
        delta=Rotation.from_matrix(prior.transpose(0,2,1)@relative).magnitude()
        lower=gear[:,s,3:,2].min(1)
        on_ice=np.exp(-.5*(lower/.055)**2)
        excess=np.clip((delta-1.02)/1.10,0,1)
        desired=G[:,k]@blend(relative,prior,excess*(.34+.38*(1-on_ice))*adjust)
        rate=Rotation.from_matrix(world[1:]@world[:-1].transpose(0,2,1)).as_rotvec()
        angular=np.r_[0,np.linalg.norm(np.diff(rate,axis=0),axis=1),0]
        centre=gear[:,s,:3].mean(1)
        step=np.r_[0,np.linalg.norm(np.diff(centre,n=2,axis=0),axis=1),0]
        flag=np.maximum(np.clip((angular-.12)/.47,0,1),np.clip((step-.017)/.058,0,1))
        severity=gaussian_filter1d(maximum_filter1d(flag,7),1.25)*adjust
        orientation=blend(desired,averaged_orientation(desired,2.0),severity*.96)
        smooth=savgol_filter(centre,11,2,axis=0)
        correction=(smooth-centre)*severity[:,None]
        ray=unit(centre-cam.midpoint['centre']*scale)
        depth=(correction*ray).sum(1)[:,None]*ray;lateral=correction-depth
        _,jac=cam.with_jacobian(centre[:,None]/scale,np.arange(len(t)))
        drift=np.linalg.norm((jac[:,0]@lateral[:,:,None])[:,:,0]/scale,axis=1)
        correction=depth+lateral*np.minimum(1,6/np.maximum(drift,.001))[:,None]
        ankle=centre+correction-orientation@p['mount_local_m'][s,:3].mean(0)
        equipment_xyz=ankle[:,None]+(orientation[:,None]@shoes[s,:,:,None])[...,0]
        desired_floor=np.where(on_ice>.45,np.maximum(lower,0),np.maximum(equipment_xyz[:,:,2].min(1),0))
        z=desired_floor-equipment_xyz[:,:,2].min(1)
        ankle[:,2]+=adjust*(on_ice*z+(1-on_ice)*np.maximum(z,0))
        hip,knee,_=planted_leg(local,G,j,p['rest'],s,j[:,a]-ankle)
        fitted[:,h]=hip;fitted[:,k]=knee
        shank=G[:,0]@hip@knee;fitted[:,a]=shank.transpose(0,2,1)@orientation
        fixed=adjust<1e-10
        for bone in (h,k,a):
            fitted[fixed,bone]=local[fixed,bone]
    q=p['local_quaternion'].copy()
    for bone in (1,2,4,5,7,8):
        updated=make_quat(fitted[:,bone]);q[:,bone]=updated*(-1 if updated[0]@q[0,bone]<0 else 1)
    dest=path.with_name(version+'.npz')
    data=dict(p,local_quaternion=q,skate_transport_parent_sha256=_sha256(path),
              finishing_support_reference_sha256=_sha256(earlier),
              photographed_skate_observation_sha256=np.asarray([_sha256(f) for f in observations],dtype='U64'))
    ProgrammeMotion(data);write_packet(dest,**data)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'source_skate_temporal_transport',path=str(dest),sha256=_sha256(dest))
    return dest
