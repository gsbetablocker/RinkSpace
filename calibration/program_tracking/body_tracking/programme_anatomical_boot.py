"""Fit rigid boot lasts to the shaped feet and re-seat the legs on the filmed runners."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .body_prior import SMPLX_MODEL
from .programme_seed import log, write_packet
from .programme_world_ik import swing, unit
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices
from .programme_world_player import equipment
from .segment_mass_proxy import tetraVolumeProperties


def shaped_lasts(packet):
    mount = packet['mount_local_m']
    shell = equipment(mount)[:, :14].copy()
    with np.load(SMPLX_MODEL) as body:
        shaped = body['v_template'] + body['shapedirs'][:, :, :10] @ packet['betas']
        owner = body['weights'].argmax(1)
    shifts = []
    for side in (0, 1):
        foot = shaped[np.isin(owner, [7+side, 10+side])] - packet['rest'][7+side]
        sole = foot[foot[:, 1] < -.025]
        low, high = np.quantile(sole, [.002, .998], axis=0)
        toe, heel = mount[side, 1:3]
        centre = (low+high)/2
        shift = np.array([centre[0], low[1]-.004-toe[1], centre[2]-(toe[2]+heel[2])/2])
        shifts.append(shift)
        profile = shell[side].reshape(2, 7, 3)
        profile += shift
        profile[:, [0, 6], 2] = low[2]-.004
        profile[:, [1, 2], 2] = high[2]+.004
        for k in range(7):
            z = profile[0,k,2]
            if k in (4,5):
                # The tongue and back collar wrap the shank at the ankle.
                profile[:,k,0] -= shift[0]*.76
                continue
            band = sole[np.abs(sole[:,2]-z)<(.055 if k in (0,1,2,6) else .065)]
            if len(band):
                a,b=np.quantile(band[:,0],[.005,.995])
                profile[:,k,0] = [min(profile[0,k,0],a-.004),max(profile[1,k,0],b+.004)]
    return mount+np.array(shifts)[:,None],shell,np.array(shifts)


def reseat(root, local, packet, targets, ankle_rot, knee_guide=None):
    """Two-link IK preserving the photographed bend plane and material ankle orientation."""
    j,r,_,_ = evaluate_fk(root,local,packet,packet['mount_local_m'])
    hips = j[:,[1,2]]
    thigh=j[:,[4,5]]-hips
    shin=j[:,[7,8]]-j[:,[4,5]]
    lengths=np.linalg.norm(thigh,axis=2),np.linalg.norm(shin,axis=2)
    reach=lengths[0]+lengths[1]-.0005
    delta=np.zeros_like(root)
    for _ in range(5):
        for s in (0,1):
            axis=targets[:,s]-hips[:,s]-delta
            excess=np.maximum(np.linalg.norm(axis,axis=1)-reach[:,s],0.)
            delta+=excess[:,None]*unit(axis)
    for s in (0,1):
        v=targets[:,s]-hips[:,s]-delta
        d=np.linalg.norm(v,axis=1).clip(1e-6)
        axis=v/d[:,None]
        # Transport the observed knee plane with the leg, including near extension.
        old_axis=unit(j[:,7+s]-hips[:,s])
        normal=unit(thigh[:,s]-old_axis*(old_axis*thigh[:,s]).sum(1)[:,None])
        normal=(swing(old_axis,axis)@normal[:,:,None])[...,0]
        if knee_guide is not None:
            bent=knee_guide[:,s]-hips[:,s]-delta
            projected=bent-(bent*axis).sum(1)[:,None]*axis
            length=np.linalg.norm(projected,axis=1)
            normal=np.where((length>.002)[:,None],unit(projected),normal)
        a,b=lengths[0][:,s],lengths[1][:,s]
        along=(a*a-b*b+d*d)/(2*d)
        bent=axis*along[:,None]+normal*np.sqrt(np.maximum(a*a-along**2,0))[:,None]
        thigh_r=swing(thigh[:,s],bent)@r[:,1+s]
        shin_r=swing(shin[:,s],v-bent)@r[:,4+s]
        local[:,1+s]=r[:,0].swapaxes(-1,-2)@thigh_r
        local[:,4+s]=thigh_r.swapaxes(-1,-2)@shin_r
        local[:,7+s]=shin_r.swapaxes(-1,-2)@ankle_rot[:,s]
    return root+delta,local


def filmed_leg_reach(reg,out,path,reference,knees,roles,version):
    """Retarget a source-verified knee and runner path to the new rigid anatomical mount."""
    from .programme_pivot_motion import ease
    from .programme_world_fit import calibration
    rec,clock,_,cam=calibration(reg);m=ProgrammeMotion(path);old=ProgrammeMotion(reference);p=m.packet
    for key in ['source_sha256','camera_sha256','time_base','pts','rest']:
        np.testing.assert_array_equal(p[key],old.packet[key])
    readings=json.loads(knees.read_text(encoding='utf8'));support=json.loads(roles.read_text(encoding='utf8'))
    if (support['knee_sha256']!=_sha256(knees) or readings['source_sha256']!=rec['source']['sha256']
            or support['source_sha256']!=rec['source']['sha256']):raise ValueError('Unbound leg path')
    root=p['pelvis_world_m'].copy();loc=quat_matrices(p['local_quaternion'])
    measured=[v['pts']*p['time_base'][0]/p['time_base'][1] for v in readings['samples'] if v['kind']=='toe']
    # The airborne crossed legs are scored as a pair. The later extension has
    # a photographed, named free leg and an independently verified support blade.
    intervals=[(min(measured),max(measured),[0,1]),(*support['named_source_s'],[int(support['free']=='right')])]
    for a,b,sides in intervals:
        fade=.19;rows=np.flatnonzero((m.times>=a-fade)&(m.times<=b+fade));t=m.times[rows]
        if len(np.unique(cam.shot_ids[rows]))!=1:raise ValueError('Leg path crosses a cut')
        w=ease((t-a+fade)/fade)*ease((b+fade-t)/fade)
        now=m(t);src=old(t);j,r=now['joints'],now['rotations'];knee=j[:,[4,5]].copy()
        ank=j[:,[7,8]].copy();ang=r[:,[7,8]].copy()
        for s in sides:
            A=Rotation.from_matrix(ang[:,s]);B=Rotation.from_matrix(src['rotations'][:,7+s])
            ang[:,s]=(A*Rotation.from_rotvec(w[:,None]*(A.inv()*B).as_rotvec())).as_matrix()
            target=(1-w[:,None])*now['skates'][:,s,4]+w[:,None]*src['skates'][:,s,4]
            ank[:,s]=target-ang[:,s]@p['mount_local_m'][s,4]
            knee[:,s]+=w[:,None]*(src['joints'][:,4+s]-knee[:,s])
        root[rows],loc[rows]=reseat(root[rows],loc[rows],p,ank,ang,knee)
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=make_quat(loc),
              filmed_leg_reach_parent_sha256=_sha256(path),filmed_leg_reach_reference_sha256=_sha256(reference),
              filmed_leg_reach_roles_sha256=_sha256(roles)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'observed_leg_reach_on_anatomical_rig',path=str(dest),parent=_sha256(path),reference=_sha256(reference))
    return dest


def fit(out,path,version):
    motion=ProgrammeMotion(path);p=dict(motion.packet)
    mount,shell,shift=shaped_lasts(p)
    local=quat_matrices(p['local_quaternion'])
    root=p['pelvis_world_m'].copy()
    j,r,old_gear,_=evaluate_fk(root,local,p,p['mount_local_m'])
    ankle=r[:,[7,8]].copy()
    target=j[:,[7,8]]-(ankle@shift[:,:,None])[...,0]
    for s in (0,1):
        toe=Rotation.from_matrix(local[:,10+s]).as_rotvec()
        toe=gaussian_filter1d(toe,1.6,axis=0,mode='nearest')
        size=np.maximum(np.linalg.norm(toe,axis=1,keepdims=True),1.e-10)
        limit=np.deg2rad(3.)
        local[:,10+s]=Rotation.from_rotvec(toe*(limit*np.tanh(size/limit)/size)).as_matrix()
    root,local=reseat(root,local,p,target,ankle)
    p.update(pelvis_world_m=root,local_quaternion=make_quat(local),mount_local_m=mount,
             boot_shell_local_m=shell,boot_anatomy_parent_sha256=_sha256(path),
             boot_anatomy_translation_m=shift,boot_shaped_model_sha256=_sha256(SMPLX_MODEL))
    if 'relative_mass_per_skate' in p:
        np.testing.assert_equal(p['mass_ids'][-2:],[7,8])
        mass=[tetraVolumeProperties(x) for x in equipment(p)]
        p['mass_offsets'][-2:]=[g[1] for g in mass]
        p['mass_inertia'][-2:]=[g[2] for g in mass]
    _,_,new_gear,_=evaluate_fk(root,local,p,mount)
    change=float(np.linalg.norm(old_gear-new_gear,axis=-1).max())
    dest=path.with_name(version+'.npz')
    write_packet(dest,**p)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'shaped_foot_rigid_boot_fit',path=str(dest),parent=_sha256(path),shifts_m=shift.tolist(),
        maximum_material_change_m=change)
    return dest


def floor_banks(reg,out,path,version):
    """Revolve the leather and posed foot about the blade chord, preserving its filmed centre."""
    from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
    motion=ProgrammeMotion(path);p=dict(motion.packet)
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    if seq.meta['variant']['parameter_sha256'] != _sha256(path):
        raise ValueError('Wrong posed foot surfaces for edge repair')
    np.testing.assert_array_equal(cat.pts,p['pts'])
    with np.load(SMPLX_MODEL) as z:
        owner=z['weights'].argmax(1)
    loc=quat_matrices(p['local_quaternion']);root=p['pelvis_world_m'].copy()
    j,r,gear,_=evaluate_fk(root,loc,p,p['mount_local_m'])
    target=j[:,[7,8]].copy();ang=r[:,[7,8]].copy()
    shell=equipment(p)[:,:14];mount=p['mount_local_m']
    for s in (0,1):
        foot=np.flatnonzero(np.isin(owner,[7+s,10+s]))
        pts=np.concatenate([seq.vertices[i:i+64,foot] for i in range(0,len(j),64)])
        old=ang[:,s].copy()
        footlocal=np.einsum('nij,nvi->nvj',old,pts-j[:,None,7+s])
        centre=mount[s,4];axis=unit(mount[s,5]-mount[s,3])
        surf=np.concatenate((footlocal,np.broadcast_to(shell[s],(len(j),14,3))),axis=1)-centre
        # Filter only rapid local ankle turn-rate reversals. Carry the result
        # about the photographed runner, including on the airborne foot.
        step=loc[:-1,7+s].swapaxes(1,2)@loc[1:,7+s]
        rates=Rotation.from_matrix(step).as_rotvec()
        jerk=np.r_[0.,np.linalg.norm(np.diff(rates,axis=0),axis=1),0.]
        weight=gaussian_filter1d(maximum_filter1d(np.clip((jerk-np.deg2rad(10))/.16,0,1),9),1.7)
        q=p['local_quaternion'][:,7+s]
        smooth=gaussian_filter1d(q,1.5,axis=0,mode='nearest')
        ang[:,s]=r[:,4+s]@quat_matrices(q+(smooth-q)*weight[:,None])
        rail=mount[s,3:]-centre
        # If the blade itself crosses the ice, correct its height before roll.
        mid=gear[:,s,4].copy()
        old_floor=gear[:,s,3:,2].min(1)
        mid[:,2]+=np.maximum(old_floor,0.)-old_floor
        cur=ang[:,s,2,:]
        mid[:,2]+=(old[:,2,:]@rail.T).min(1)-(cur@rail.T).min(1)
        options=np.deg2rad(np.arange(-88,89,2))
        twists=Rotation.from_rotvec(options[:,None]*axis).as_matrix()
        z=mid[:,2]+np.einsum('nvi,ni->nv',surf,cur).min(1)
        ids=np.flatnonzero(z<.0015)
        angles=np.zeros(len(j))
        for ix in np.array_split(ids,max(1,len(ids)//48)):
            if not len(ix):continue
            normal=np.einsum('bi,kij->bkj',cur[ix],twists)
            base=surf[ix]@normal.swapaxes(1,2)
            floor=base.min(1)+mid[ix,2,None]
            loss=(options[None]/.42)**2+(np.minimum(floor-.0015,0.)/.0006)**2
            angles[ix]=options[loss.argmin(1)]
        angles=gaussian_filter1d(angles,1.55,mode='nearest')
        ang[:,s]=ang[:,s]@Rotation.from_rotvec(angles[:,None]*axis).as_matrix()
        normal=ang[:,s,2,:]
        z=mid[:,2]+np.einsum('nvi,ni->nv',surf,normal).min(1)
        residual=np.maximum(-z+.0007,0.)
        mid[:,2]+=np.maximum(residual,gaussian_filter1d(maximum_filter1d(residual,5),1.15))
        target[:,s]=mid-(ang[:,s]@centre)
    root,loc=reseat(root,loc,p,target,ang)
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=make_quat(loc),
                             boot_bank_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'posed_feet_and_runners_on_ice',parent=_sha256(path),path=str(dest))
    return dest


def settle_leg_rates(out,path,version):
    """Regularize short leg reversals after steep bank and near-extension inverse kinematics."""
    motion=ProgrammeMotion(path);p=motion.packet;q=p['local_quaternion'].copy()
    ctr=np.arange(len(q))
    for _ in range(2):
        for joint in (1,2,4,5,7,8):
            previous=quat_matrices(q[:,joint])
            step=Rotation.from_matrix(previous[:-1].swapaxes(1,2)@previous[1:]).as_rotvec()
            accel=np.linalg.norm(np.diff(step,axis=0),axis=1)
            rows=np.flatnonzero(accel>np.deg2rad(12))+1
            if not len(rows):continue
            span=np.min(np.abs(ctr[:,None]-rows[None]),axis=1)
            weight=np.clip((8-span)/5,0,1)
            weight=weight**3*(10-15*weight+6*weight**2)
            smooth=gaussian_filter1d(q[:,joint],1.5,axis=0,mode='nearest')
            q[:,joint]+=(smooth-q[:,joint])*weight[:,None]
            q[:,joint]/=np.linalg.norm(q[:,joint],axis=1,keepdims=True)
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=q,boot_rate_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'settled_leg_rate_reversals',parent=_sha256(path),path=str(dest))
    return dest


def review(reg,path):
    from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
    from rinkspace.viewer3d.open_boot_topology import open_boot_shell
    motion=ProgrammeMotion(path);p=motion.packet;digest=_sha256(path)
    cat=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    seq=CachedSequence.from_variant(cat,cat.variants[0])
    if seq.meta['variant']['parameter_sha256']!=digest:raise ValueError('Wrong full skin cache')
    np.testing.assert_array_equal(cat.pts,p['pts'])
    with np.load(SMPLX_MODEL) as model:
        shaped=model['v_template']+model['shapedirs'][:,:,:10]@p['betas']
        owner=model['weights'].argmax(1)
    shell=equipment(p)[:,:14]
    result=dict(source_sha256=str(p['source_sha256']),parameter_sha256=digest,
                model_sha256=_sha256(SMPLX_MODEL),native_exposures=len(motion.times),feet={})
    for side in (0,1):
        ids=np.flatnonzero(np.isin(owner,[7+side,10+side]))
        plantar=(shaped[ids]-p['rest'][7+side])[:,1]<-.025
        profile=shell[side]
        triangles=open_boot_shell(profile)[0][:5]
        perimeter=profile[:7,1:]
        edges=np.roll(perimeter,-1,axis=0)-perimeter
        lateral=[];outside=[];floor=[];toe_box=[];under_sole=[]
        for k in range(0,len(motion.times),96):
            ix=np.arange(k,min(k+96,len(motion.times)))
            state=motion(motion.times[ix]);j=state['joints'][:,7+side];r=state['rotations'][:,7+side]
            xyz=seq.vertices[k:k+len(ix),ids]
            foot=np.einsum('nij,nvi->nvj',r,xyz-j[:,None])
            excess=np.full(foot.shape[:2],np.nan)
            for face in triangles:
                corners=profile[face,1:]
                transform=np.linalg.inv((corners[1:]-corners[0]).T)
                coords=(foot[:,:,1:]-corners[0])@transform.T
                w=np.concatenate((1-coords.sum(2,keepdims=True),coords),axis=2)
                inside=w.min(2)>=-1e-6
                lo=w@profile[face,0];hi=w@profile[face+7,0]
                excess[inside]=np.maximum(lo-foot[:,:,0],foot[:,:,0]-hi)[inside]
            lateral.append(np.nanmax(excess[:,plantar],axis=1))
            outside.append(np.mean(~np.isfinite(excess[:,plantar]),axis=1))
            floor.append(xyz[:,plantar,2].min(1))
            # Score the instep as well as the plantar patch. The shank may
            # leave through the collar, so test the lower foot and the part
            # in front of the tongue. Points beyond the side profile still
            # count, even when no side-wall triangle contains their projection.
            displacement=foot[:,:,None,1:]-perimeter
            alpha=np.clip((displacement*edges).sum(-1)/(edges*edges).sum(-1),0,1)
            profile_distance=np.linalg.norm(displacement-alpha[:,:,:,None]*edges,axis=-1).min(-1)
            measured=np.where(np.isfinite(excess),np.maximum(0,excess),profile_distance)
            enclosed=(foot[:,:,1]<0)|(foot[:,:,2]>profile[4,2])
            toe_box.extend(np.where(enclosed,measured,0).max(1))
            under_sole.extend(np.maximum(0,profile[0,1]-foot[:,plantar,1].min(1)))
        lat=np.concatenate(lateral);miss=np.concatenate(outside);z=np.concatenate(floor)
        result['feet'][('left','right')[side]]=dict(plantar_material_vertices=int(plantar.sum()),
            foot_material_vertices=len(ids),
            lower_foot_or_instep_excess_p50_p95_max_m=np.quantile(toe_box,[.5,.95,1]).tolist(),
            lower_foot_or_instep_exposures_over_5mm=int(np.sum(np.asarray(toe_box)>.005)),
            worst_lower_foot_or_instep_source_s=float(motion.times[np.argmax(toe_box)]),
            sole_excess_p50_p95_max_m=np.quantile(under_sole,[.5,.95,1]).tolist(),
            lateral_excess_inside_profile_p50_p95_max_m=np.quantile(np.maximum(lat,0),[.5,.95,1]).tolist(),
            outside_sagittal_profile_fraction_p50_p95_max=np.quantile(miss,[.5,.95,1]).tolist(),
            worst_lateral_source_s=float(motion.times[np.argmax(lat)]),minimum_plantar_z_m=float(z.min()),
            maximum_internal_toe_angle_deg=float(np.rad2deg(Rotation.from_quat(p['local_quaternion'][:,10+side]).magnitude().max())))
    (path.with_suffix('')/'anatomical_boot_review.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def source_surface_review(reg,path,reference,toe_file,ice_file):
    from .programme_world_fit import calibration
    from .programme_visible_rocker import native_fragment_reads
    from .rebuild_exposure_body import moving_projection
    rec,pts,_,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    m=ProgrammeMotion(path);old=ProgrammeMotion(reference)
    for field in ('pts','source_sha256','camera_sha256'):
        np.testing.assert_array_equal(m.packet[field],old.packet[field])
    for file,key in [(toe_file,'free_shoe_surface_reads_sha256'),(ice_file,'ice_plane_source_sha256')]:
        if str(m.packet[key])!=_sha256(file):raise ValueError('Wrong source readings for shoe review')
    def projected(model,ticks,s):
        ii=np.searchsorted(pts,ticks);np.testing.assert_array_equal(pts[ii],ticks)
        tau=cam.readout_times(ii);t=model.times[ii];cloud=[]
        profile=equipment(model.packet)[s,[1,2,8,9]]
        for a in (-.5,0,.5):
            st=model(np.clip(t+a*tau,model.times[0],model.times[-1]))
            skin=st['joints'][:,7+s,None]+np.einsum('nij,kj->nki',st['rotations'][:,7+s],profile)
            cloud.append(np.concatenate((skin,st['skates'][:,s,[3,5]]),axis=1)/scale)
        points=moving_projection(cam,np.stack(cloud,1),ii)['uv']
        toe=points[:,:4];w=np.exp((toe[:,:,1]-toe[:,:,1].max(1,keepdims=True))/2.2);w/=w.sum(1,keepdims=True)
        return (toe*w[:,:,None]).sum(1),points[:,4:]
    def receipt(file):
        return dict(source_sha256=rec['source']['sha256'],parameter_sha256=_sha256(path),
                    reads_sha256=_sha256(file),reference_sha256=_sha256(reference))
    toe_doc=json.loads(toe_file.read_text(encoding='utf8'));rows=toe_doc['samples']
    toe,rail=projected(m,[r['pts'] for r in rows],int(toe_doc['foot']=='right'))
    result=receipt(toe_file);result['samples']=[]
    for i,row in enumerate(rows):
        item=dict(pts=row['pts'],role=row['role'],toe_lower_error_px=float(np.linalg.norm(toe[i]-row['toe_lower_uv'])))
        if 'heel_to_toe_rail_uv' in row:
            item['named_rail_endpoint_error_px']=np.linalg.norm(rail[i]-row['heel_to_toe_rail_uv'],axis=1).tolist()
        result['samples'].append(item)
    (path.with_suffix('')/'free_shoe_surface_review.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    ice=json.loads(ice_file.read_text(encoding='utf8'));result=receipt(ice_file);result['windows']=[]
    for win in ice['windows']:
        sides=win['foot'];a,b=win['range'];seen={}
        for name in win['materials']:
            file=ice_file.with_name(name);d=json.loads(file.read_text(encoding='utf8'))
            if d['source_sha256']!=ice['source_sha256']:raise ValueError('Different camera film')
            if 'windows' in d:
                samples=[(r['t'],r) for v in native_fragment_reads(file)['windows'] if v['side']==sides
                         for r in v['reads'] if r['role']=='fit']
            else:samples=[(r['pts']*d['time_base'][0]/d['time_base'][1],r) for r in d['samples'] if r['foot']==sides]
            for t,row in samples:
                if a<=t<=b and 'ends_uv' in row:
                    stamp=round(t*m.packet['time_base'][1]/m.packet['time_base'][0])
                    seen.setdefault(stamp,[]).append(np.mean(row['ends_uv'],axis=0))
        tt=sorted(seen);targets=np.array([np.median(seen[i],axis=0) for i in tt])
        before,after=[np.linalg.norm(projected(model,tt,int(sides=='right'))[1].mean(1)-targets,axis=1)
                      for model in (old,m)]
        result['windows'].append(dict(range_s=[a,b],native_pts=tt,development_before_px=before.tolist(),
                                      development_after_px=after.tolist()))
    (path.with_suffix('')/'ice_plane_position_review.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def allow_plantar_volume(reg,out,path,version):
    """Use the filmed poses to fit the sidewall allowance around the flexing foot skin."""
    from scipy.optimize import linprog
    from rinkspace.viewer3d.data import CachedSequence, ResultCatalog
    from rinkspace.viewer3d.open_boot_topology import open_boot_shell
    motion=ProgrammeMotion(path);p=motion.packet;sha=_sha256(path)
    catalog=ResultCatalog(reg.parents[4],config=path.with_suffix('')/'player'/'viewer3d.json')
    mesh=CachedSequence.from_variant(catalog,catalog.variants[0])
    if mesh.meta['variant']['parameter_sha256']!=sha:raise ValueError('Wrong foot skin for boot sizing')
    shell=equipment(p)[:,:14].copy()
    with np.load(SMPLX_MODEL) as body:
        shaped=body['v_template']+body['shapedirs'][:,:,:10]@p['betas']
        owners=body['weights'].argmax(1)
    for s in (0,1):
        ids=np.flatnonzero(np.isin(owners,[7+s,10+s]) & (shaped[:,1]-p['rest'][7+s,1]<-.025))
        local=[]
        for k in range(0,len(motion.times),96):
            ix=np.arange(k,min(k+96,len(motion.times)));state=motion(motion.times[ix])
            local.append(np.einsum('nij,nvi->nvj',state['rotations'][:,7+s],
                                   mesh.vertices[k:k+len(ix),ids]-state['joints'][:,None,7+s]))
        foot=np.concatenate(local).reshape(-1,3)
        profile=shell[s]
        # Longitudinal material stays inside the heel and toe. A rocker and its
        # six observed landmarks retain their saved positions independently.
        profile[[0,6,7,13],2]=np.minimum(profile[[0,6,7,13],2],foot[:,2].min()-.0008)
        profile[[1,2,8,9],2]=np.maximum(profile[[1,2,8,9],2],foot[:,2].max()+.0008)
        profile[[0,1,7,8],1]=np.minimum(profile[[0,1,7,8],1],foot[:,1].min()-.0008)
        faces=open_boot_shell(profile)[0][:5]
        for sign,off in [(-1,0),(1,7)]:
            A=[];b=[]
            for face in faces:
                corners=profile[face,1:];inv=np.linalg.inv((corners[1:]-corners[0]).T)
                ab=(foot[:,1:]-corners[0])@inv.T
                coeff=np.c_[1-ab.sum(1),ab]
                excess=sign*(foot[:,0]-coeff@profile[face+off,0])+.0009
                rows=np.flatnonzero((coeff.min(1)>=0)&(excess>0))
                if not len(rows):continue
                # Keep the worst signed deficit in each small piece of the face.
                bins=np.floor(ab[rows]*25).astype(int)@[26,1]
                order=np.lexsort((-excess[rows],bins))
                keep=rows[order[np.r_[True,np.diff(bins[order])!=0]]]
                mat=np.zeros((len(keep),7));mat[:,face]=coeff[keep]
                A.extend(-mat);b.extend(-excess[keep])
            if A:
                sol=linprog(np.ones(7),A_ub=np.array(A),b_ub=b,bounds=(0,.030),method='highs')
                if not sol.success:raise ValueError('Foot volume cannot be enclosed by the fitted boot last')
                profile[off:off+7,0]+=sign*sol.x
    update=dict(p,boot_shell_local_m=shell,boot_volume_parent_sha256=sha)
    if 'relative_mass_per_skate' in p:
        mass=[tetraVolumeProperties(x) for x in equipment(update)]
        update['mass_offsets']=p['mass_offsets'].copy();update['mass_inertia']=p['mass_inertia'].copy()
        update['mass_offsets'][-2:]=[x[1] for x in mass]
        update['mass_inertia'][-2:]=[x[2] for x in mass]
    dest=path.with_name(version+'.npz')
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'posed_plantar_volume_in_leather',parent=sha,path=str(dest))
    return dest


def follow_runner_centres(reg,out,path,files,route,version):
    """Translate each rigid, named skate toward its source chord with an ice-plane constraint."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    from .programme_world_fit import calibration
    from .programme_visible_rocker import native_fragment_reads
    rec,clock,_,camera=calibration(reg);m=ProgrammeMotion(path);p=m.packet
    np.testing.assert_array_equal(clock,p['pts'])
    route_doc=native_fragment_reads(route)
    docs=[json.loads(file.read_text(encoding='utf8')) for file in files]
    for d in [*docs,route_doc]:
        if d['source_sha256']!=rec['source']['sha256'] or d['time_base']!=p['time_base'].tolist():
            raise ValueError('Wrong source clock for runner centres')
    local=quat_matrices(p['local_quaternion']);root=p['pelvis_world_m'].copy()
    j,r,gear,_=evaluate_fk(root,local,p,p['mount_local_m'])
    controls=[{},{}]
    for d in docs:
        for row in d['samples']:
            if 'ends_uv' not in row:continue
            i=np.searchsorted(clock,row['pts']);s=int(row['foot']=='right')
            if row['pts']!=clock[i]:raise ValueError('Missing source exposure for measured runner')
            if row['role']=='fit':controls[s][i]=row['ends_uv']
    for win in route_doc['windows']:
        s=int(win['side']=='right')
        for e in win['reads']:
            if e['role']=='fit' and 'ends_uv' in e:
                i=np.argmin(abs(m.times-e['t']))
                if abs(m.times[i]-e['t'])>1e-6:raise ValueError('Runner read is between source exposures')
                controls[s][i]=e['ends_uv']
    target=j[:,[7,8]].copy()
    for s,control in enumerate(controls):
        ix=np.array(sorted(control))
        # Bind the runner at the row-time of the actual filmed material.
        ends=np.array([control[i] for i in ix]);tau=camera.readout_times(ix)
        t=np.clip(m.times[ix]+(ends[:,:,1].mean(1)/1080-.5)*tau,m.times[0],m.times[-1])
        xyz=m(t)['skates'][:,s,[3,5]]
        scale=camera.info['metres_per_scene_unit']
        uv,jac=camera.with_jacobian(xyz/scale,ix)
        J=jac.mean(1)/scale;delta=ends.mean(1)-uv.mean(1)
        # A high free foot has a vertical degree of freedom. A grounded boot
        # can move only within the ice plane. Depth has a modest metric prior.
        height=gear[ix,s,3:,2].min(1)
        free=np.clip((height-.022)/.095,0,1)
        prior=np.broadcast_to(np.eye(3),(len(ix),3,3)).copy()
        prior[:,2,2]=free
        A=J@prior
        change=(prior@np.linalg.solve(A.transpose(0,2,1)@A+np.eye(3)*40**2,
                                      A.transpose(0,2,1)@delta[:,:,None]))[...,0]
        change*=np.minimum(1,.075/np.maximum(1e-8,np.linalg.norm(change,axis=1)))[:,None]
        n=len(clock);weight=np.zeros(n);rhs=np.zeros((n,3))
        weight[ix]=1;rhs[ix]=change
        correction=np.zeros_like(rhs)
        for shot in np.unique(camera.shot_ids):
            ids=np.flatnonzero(camera.shot_ids==shot);count=len(ids)
            if not weight[ids].any():continue
            D=diags([1,-2,1],[0,1,2],shape=(count-2,count)).tocsr()
            correction[ids]=spsolve((diags(weight[ids]+.006)+24*(D.T@D)).tocsc(),rhs[ids])
        # Keep the existing bend off the full-extension singularity and hold the pelvis.
        hip=j[:,1+s];v=j[:,7+s]-hip
        reach=np.linalg.norm(j[:,4+s]-hip,axis=1)+np.linalg.norm(j[:,7+s]-j[:,4+s],axis=1)
        margin=np.maximum(np.linalg.norm(v,axis=1),reach-.006)
        gain=np.ones(n)
        for _ in range(9):
            bad=np.linalg.norm(v+gain[:,None]*correction,axis=1)>margin
            gain[bad]*=.72
        target[:,s]+=correction*gain[:,None]
    root,local=reseat(root,local,p,target,r[:,[7,8]])
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=make_quat(local),
        runner_centre_parent_sha256=_sha256(path),runner_centre_reads_sha256=[_sha256(f) for f in [*files,route]]))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_runner_centre_paths',path=str(dest),parent=_sha256(path),reads=[len(x) for x in controls])
    return dest


def filmed_upper(reg,out,path,observations,version):
    """Fit the rigid tongue and cuff to the multi-view native boot silhouettes."""
    import torch
    from .programme_photo_motion import NORMALS
    from .programme_world_fit import calibration
    from .rebuild_exposure_body import moving_projection
    rec,pts,_,cam=calibration(reg);motion=ProgrammeMotion(path);p=motion.packet
    with np.load(observations) as z:
        np.testing.assert_array_equal(z['pts'],pts)
        if str(z['source_sha256'])!=rec['source']['sha256'] or str(p['photo_motion_evidence_sha256'])!=_sha256(observations):
            raise ValueError('Wrong native mask evidence for boot upper')
        bounds=z['bounds'];weight=z['bound_weight']
    def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    profile=equipment(p)[:,:14].copy();scale=cam.info['metres_per_scene_unit']
    pixels=[];jacob=[];runner=[]
    for k in range(0,len(pts),96):
        ix=np.arange(k,min(k+96,len(pts)));ts=motion.times[ix];tau=cam.readout_times(ix);nodes=[]
        for a in (-.5,0,.5):
            state=motion(np.clip(ts+a*tau,motion.times[0],motion.times[-1]))
            ar=state['rotations'][:,[7,8]]
            boot=state['joints'][:,[7,8],None]+np.einsum('nsij,skj->nski',ar,profile)
            if a==0:
                _,J=cam.with_jacobian(boot.reshape(len(ix),28,3)/scale,ix)
                jacob.extend(J.reshape(len(ix),2,14,2,3)@ar[:,:,None]/scale)
            nodes.append(np.concatenate((boot.reshape(len(ix),28,3),state['skates'][:,:,3:].reshape(len(ix),6,3)),1)/scale)
        proj=moving_projection(cam,np.stack(nodes,1),ix)['uv']
        pixels.extend(proj[:,:28].reshape(-1,2,14,2));runner.extend(proj[:,28:].reshape(-1,2,3,2))
    threshold=weight>.34;axes=T(NORMALS.T);par=T(profile)
    left,side=np.nonzero(threshold)
    uv=T(np.array(pixels)[left,side]);J=T(np.array(jacob)[left,side]);target=T(bounds[left,side])
    steel=(T(np.array(runner)[left,side])@axes).amax(1);w=T(weight[left,side])
    side=torch.as_tensor(side,dtype=torch.long,device='cuda')
    ctrl=torch.nn.Parameter(T(np.zeros((2,7,4))))
    # The outsole and toe box enclose the posed plantar surface. The ankle
    # opening may translate, tilt and narrow independently on either side.
    limits=T([[0,0,0,0],[0,0,0,0],[0,0,0,0],[.006,.004,.009,.010],
              [.022,.009,.040,.026],[.022,.009,.040,.023],[0,0,0,0]])
    optimizer=torch.optim.Adam([ctrl],lr=.045)
    for epoch in range(140):
        d=torch.tanh(ctrl)*limits
        change=torch.stack([torch.cat(((d[:,:,0]+a*d[:,:,1])[:,:,None],d[:,:,2:]),2) for a in (-1,1)],1).reshape(2,14,3)
        cloud=uv+(J@change[side,:,:,None])[...,0]
        hull=(cloud@axes).amax(1);metal=torch.maximum(hull,steel)
        excess=(hull-target).clamp_min(0)+(target-metal).clamp_min(0)
        loss=(w*((1+(excess/4)**2).sqrt()-1).mean(1)).sum()/w.sum()
        loss+=.045*(torch.tanh(ctrl)**2).mean()
        # The ankle joint fits inside the collar even when film shows a small cuff.
        fitted=par+change
        loss+=10*((.012-fitted[:,[4,5],1]).clamp_min(0)/.01).square().mean()
        loss+=3*((fitted[:,[4,5],0]+.016).clamp_min(0)/.01).square().mean()
        loss+=3*((.016-fitted[:,[11,12],0]).clamp_min(0)/.01).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        if epoch in (75,110):optimizer.param_groups[0]['lr']*=.4
    shell=fitted.detach().cpu().numpy().astype(float)
    mount=p['mount_local_m'].copy()
    mount[:,0]+=np.mean(shell[:,[4,5,11,12]]-profile[:,[4,5,11,12]],axis=1)
    update=dict(p,mount_local_m=mount,boot_shell_local_m=shell,boot_upper_parent_sha256=_sha256(path))
    if 'relative_mass_per_skate' in p:
        mass=[tetraVolumeProperties(x) for x in equipment(update)]
        update['mass_offsets']=p['mass_offsets'].copy();update['mass_inertia']=p['mass_inertia'].copy()
        update['mass_offsets'][-2:]=[x[1] for x in mass];update['mass_inertia'][-2:]=[x[2] for x in mass]
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'measured_leather_cuff',parent=_sha256(path),path=str(dest),samples=len(uv))
    return dest


def ice_plane_position(reg,out,path,reads,photo,version,*,previous_reads=None,fit_torso_height=False):
    """Resolve common ice-plane position using the filmed steel and visible upper limbs."""
    from scipy.interpolate import BSpline
    from scipy.optimize import least_squares
    from .programme_pivot_motion import ease
    from .programme_world_fit import calibration
    from .programme_visible_rocker import native_fragment_reads
    rec,pts,_,cam=calibration(reg);m=ProgrammeMotion(path);p=m.packet
    doc=json.loads(reads.read_text(encoding='utf8'))
    if doc['source_sha256']!=rec['source']['sha256'] or _sha256(photo)!=str(p['photo_motion_evidence_sha256']):
        raise ValueError('Wrong film for ice-plane placement')
    with np.load(photo) as z:
        np.testing.assert_array_equal(z['pts'],pts);body=z['photo']
    root=p['pelvis_world_m'].copy();records=[];hashes={};scale=cam.info['metres_per_scene_unit']
    rotations=p['local_quaternion'].copy()
    windows=doc['windows']
    inherited=[]
    if previous_reads is not None:
        previous=json.loads(previous_reads.read_text(encoding='utf8'))
        acceptable={_sha256(previous_reads)}
        if fit_torso_height:acceptable.add(_sha256(reads))
        if (str(p['ice_plane_source_sha256']) not in acceptable or previous['source_sha256']!=doc['source_sha256']
                or doc.get('previous_sha256')!=_sha256(previous_reads) or windows[:len(previous['windows'])]!=previous['windows']):
            raise ValueError('Different ice-plane observations in previous fit')
        inherited=p['ice_plane_material_sha256'].tolist()
        windows=windows[len(previous['windows']):]
    for window in windows:
        a,b=window['range'];s=int(window['foot']=='right')
        ix=np.flatnonzero((m.times>=a-1e-8)&(m.times<=b+1e-8));t=m.times[ix]
        if len(np.unique(cam.shot_ids[ix]))!=1:raise ValueError('Depth evidence crosses a camera cut')
        observed={}
        for filename in window['materials']:
            file=reads.with_name(filename);d=json.loads(file.read_text(encoding='utf8'));hashes[filename]=_sha256(file)
            if d['source_sha256']!=doc['source_sha256']:raise ValueError('Different native steel film')
            if 'windows' in d:
                rows=[(r['t'],r) for win in native_fragment_reads(file)['windows']
                      if win['side']==window['foot'] for r in win['reads'] if r['role']=='fit']
            else:rows=[(r['pts']*p['time_base'][0]/p['time_base'][1],r) for r in d['samples'] if r['foot']==window['foot']]
            for tt,row in rows:
                if 'ends_uv' in row and a<=tt<=b:
                    observed.setdefault(int(np.argmin(abs(t-tt))),[]).append(np.array(row['ends_uv']).mean(0))
        ii=np.array(sorted(observed));aim=np.stack([np.median(observed[k],axis=0) for k in ii])
        tau=cam.readout_times(ix[ii]);sample=m(t[ii]+tau*(aim[:,1]/1080-.5))
        xyz=sample['skates'][:,s,[3,5]]
        uv,J=cam.with_jacobian(xyz/scale,ix[ii]);J=J.mean(1)[:,:,:2]/scale
        diff=uv.mean(1)-aim
        state=m(t);uv0,J0=cam.with_jacobian(state['joints'][:,[16,17,18,19,20,21]]/scale,ix)
        raw=body[ix,5:11];err=np.nan_to_num(uv0-raw[:,:,:2])
        good=(raw[:,:,2]>1.9)&(np.linalg.norm(err,axis=2)<28)
        u=(t-t[0])/.14;B=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
        fill=ease((t-t[0])/.26)*ease((t[-1]-t)/.26);B*=fill[:,None]
        def residual(v):
            shift=B@v.reshape(-1,2)
            boots=diff+(J@shift[ii,:,None])[...,0]
            change=(J0[:,:,:,:2]@shift[:,None,:,None])[...,0]/scale
            # Pixel priors on upper-body placement limit weak camera-depth motion.
            upper=(change+.4*err)[good]
            return np.r_[boots.ravel()/3.5,upper.ravel()/(10*np.sqrt(max(1,good.sum()/len(ii)))),
                         np.diff(shift,n=2,axis=0).ravel()/(.0042*np.sqrt(len(t)/len(ii))),
                         shift.ravel()/(.28*np.sqrt(len(t)/len(ii))),v/.40]
        initial=np.zeros(2*B.shape[1]);answer=least_squares(residual,initial,loss='soft_l1',max_nfev=28)
        move=B@answer.x.reshape(-1,2)
        if fit_torso_height:
            from .programme_world_ik import planted_leg
            def stance_residual(v):
                shift=B@v.reshape(-1,3)
                boots=diff+(J@shift[ii,:2,None])[...,0]
                upper=(err+(J0@shift[:,None,:,None])[...,0]/scale)[good]
                native_per_read=np.sqrt(len(t)/len(ii))
                return np.r_[boots.ravel()/1.8,upper.ravel()/(5*np.sqrt(max(1,good.sum()/len(ii)))),
                             (np.diff(shift,n=2,axis=0)/[.004,.004,.0017]).ravel()/native_per_read,
                             (shift/[.40,.40,.065]).ravel()/native_per_read,v/np.tile([.60,.60,.09],B.shape[1])]
            # Move the torso in height while the blades retain their photographed
            # ice heights. A shallow camera angle can otherwise trade centimetres
            # of apparent blade separation for a much larger error in rink depth.
            limit=np.tile([1.25,1.25,.12],B.shape[1])
            solution=least_squares(stance_residual,np.zeros(len(limit)),bounds=(-limit,limit),loss='soft_l1',max_nfev=40)
            shift=B@solution.x.reshape(-1,3);move=shift[:,:2]
            vertical=np.zeros_like(shift);vertical[:,2]=shift[:,2]
            j=state['joints'];r=state['rotations'];local=quat_matrices(rotations[ix])
            for side in (0,1):
                bones=[1+side,4+side,7+side]
                local[:,bones]=np.stack(planted_leg(local,r,j,p['rest'],side,vertical),axis=1)
            q=make_quat(local);rotations[ix]=np.where((q*rotations[ix]).sum(2,keepdims=True)<0,-q,q)
            root[ix,2]+=vertical[:,2]
        root[ix,:2]+=move
        records.append(dict(range_s=[a,b],marked_exposures=len(ii),maximum_ice_plane_change_m=float(np.linalg.norm(move,axis=1).max()),
                            before_px=np.linalg.norm(diff,axis=1).tolist(),after_px=np.linalg.norm(diff+(J@move[ii,:,None])[...,0],axis=1).tolist()))
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=rotations,ice_plane_parent_sha256=_sha256(path),
                             ice_plane_source_sha256=_sha256(reads),ice_plane_material_sha256=list(dict.fromkeys([*inherited,*hashes.values()]))))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_ice_plane_placement',parent=_sha256(path),path=str(dest),windows=records,materials=hashes)
    return dest


def unweight_kneeling_boot(out,path,knees,version):
    """Unbank an unloaded skate above the ice without displacing its supported knee."""
    doc=json.loads(knees.read_text(encoding='utf8'));m=ProgrammeMotion(path);p=m.packet
    if doc['source_sha256']!=str(p['source_sha256']):raise ValueError('Wrong knee support film')
    loc=quat_matrices(p['local_quaternion']);j,r,_,_=evaluate_fk(p['pelvis_world_m'],loc,p,p['mount_local_m'])
    skin=equipment(p);geom=np.concatenate((skin[:,:14],p['mount_local_m'][:,3:]),axis=1)
    for s in (0,1):
        weight=np.zeros(len(j))
        for row in doc['knee_contacts']:
            if row['side']!=('left','right')[s]:continue
            a,b=row['range']
            weight=np.maximum(weight,np.clip((.2-np.maximum(a-m.times,m.times-b))/.2,0,1))
        ids=np.flatnonzero(weight>0);ankle=j[ids,7+s]
        base=r[ids,7+s];theta=np.zeros_like(ankle)
        rail=(ankle[:,None]+np.einsum('nij,kj->nki',base,geom[s,-3:]))[:,:,2].min(1)
        w=weight[ids]*np.clip((rail-.003)/.012,0,1)
        for _ in range(8):
            delta=Rotation.from_rotvec(theta).as_matrix()
            lever=np.einsum('nij,kj->nki',delta@base,geom[s])
            k=(ankle[:,None,2]+lever[:,:,2]).argmin(1)
            arm=lever[np.arange(len(ids)),k];h=arm[:,2]+ankle[:,2]
            axis=np.cross(arm,[0.,0.,1.])
            step=np.maximum(.0018-h,0.)/np.maximum(np.sum(axis**2,axis=1),.001)
            theta+=axis*np.minimum(step,.8)[:,None]*w[:,None]
            theta=gaussian_filter1d(theta,1.1,axis=0,mode='nearest')
            theta*=np.minimum(1.,.17/np.maximum(1e-8,np.linalg.norm(theta,axis=1)))[:,None]
        loc[ids,7+s]=r[ids,4+s].swapaxes(1,2)@Rotation.from_rotvec(theta).as_matrix()@base
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,local_quaternion=make_quat(loc),kneeling_boot_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'unweighted_boot_over_supported_knee',path=str(dest),parent=_sha256(path))
    return dest


def free_shoe_surface(reg,out,path,reads,knees,shoes,version):
    """Fit the visible toe box and named runner on the extended free leg."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from scipy.interpolate import BSpline
    from .programme_pivot_motion import ease
    from .programme_world_fit import calibration
    from .rebuild_exposure_body import moving_projection
    m=ProgrammeMotion(path);p=m.packet;rec,pts,_,cam=calibration(reg);scale=cam.info['metres_per_scene_unit']
    docs=[json.loads(x.read_text(encoding='utf8')) for x in (reads,knees,shoes) if x is not None]
    if any(d['source_sha256']!=rec['source']['sha256'] for d in docs):raise ValueError('Wrong free skate film')
    doc=docs[0];a,b=doc['range'];s=int(doc['foot']=='right')
    free_swing=any('boot_centre_uv' in row for row in doc['samples'])
    ix=np.flatnonzero((m.times>=a-.17)&(m.times<=b+.17));t=m.times[ix]
    if not np.all(cam.shot_ids[ix]==doc['shot']):raise ValueError('Free skate crosses a cut')
    def T(x):return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')
    def geom(st):
        j,r=st['joints'],st['rotations']
        return np.concatenate((j[:,4+s,None],j[:,7+s,None]+np.einsum('nij,kj->nki',r[:,7+s],material)),axis=1)
    material=np.vstack((p['mount_local_m'][s],equipment(p)[s,[1,2,8,9]]));st=m(t)
    tau=cam.readout_times(ix);base=geom(st);_,der=cam.with_jacobian(base/scale,ix)
    uv0=moving_projection(cam,np.stack([geom(m(t+v*tau)) for v in (-.5,0,.5)],1)/scale,ix)['uv']
    origin=T(base);uv=T(uv0);J=T(der/scale);exposure=T(tau[:,None]*(uv0[:,:,1]/1079-.5))
    loc=quat_matrices(p['local_quaternion']);chain=[1+s,4+s,7+s];local=T(loc[ix][:,chain])
    parent=T(st['rotations'][:,0]);hip=T(st['joints'][:,1+s]);rest=T(p['rest']);points=T(material)
    u=(t-t[0])/.048;basis=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
    fade=ease((t-t[0])/.15)*ease((t[-1]-t)/.15);B=T(basis*fade[:,None])
    ctrl=torch.nn.Parameter(T(np.zeros((B.shape[1],9))))
    obs=[]
    for k,d in enumerate(docs):
        for row in d['samples']:
            if row.get('role')!='fit' or row['pts']<pts[ix[0]] or row['pts']>pts[ix[-1]]:continue
            i=np.searchsorted(pts[ix],row['pts'])
            if k==0:
                for field,tag in [('toe_lower_uv','toe'),('boot_centre_uv','boot'),('knee_uv','knee')]:
                    if field in row:obs.append((i,tag,T(row[field]),row['sigma_px']))
                if 'heel_to_toe_rail_uv' in row:obs.append((i,'rail',T(row['heel_to_toe_rail_uv']),4.))
                if 'rail_ends_uv' in row:obs.append((i,'unordered',T(row['rail_ends_uv']),row.get('rail_sigma_px',4.)))
            else:
                name='uv' if k==1 else 'boot_centres';v=row.get(name,[])
                if row['kind']=='extension' and len(v)==2:obs.append((i,'knee' if k==1 else 'boot',T(v[1]),8.))
    opt=torch.optim.Adam([ctrl],lr=.017)
    for it in range(210):
        angles=(B@ctrl).reshape(len(t),3,3);pose=local@axis_angle_to_matrix(angles)
        thigh=parent@pose[:,0];knee=hip+thigh@(rest[4+s]-rest[1+s])
        shin=thigh@pose[:,1];ank=knee+shin@(rest[7+s]-rest[4+s]);ang=shin@pose[:,2]
        nodes=torch.cat((knee[:,None],ank[:,None]+(ang[:,None]@points[:,:,None])[...,0]),1)
        shift=nodes-origin
        image=uv+(J@(shift+torch.gradient(shift,spacing=(.02,),dim=0)[0]*exposure[:,:,None])[...,None])[...,0]
        toe=image[:,7:];toe=(toe*torch.softmax(toe[:,:,1]/2.2,dim=1)[:,:,None]).sum(1)
        values={'toe':toe,'knee':image[:,0],'boot':image[:,1:4].mean(1),'rail':image[:,[4,6]]}
        errors=[]
        for i,tag,goal,sigma in obs:
            if tag=='unordered':
                projected=values['rail'][i]
                delta=torch.minimum((projected-goal).square().mean(),(projected.flip([0])-goal).square().mean())
                errors.append(delta/sigma**2)
            else:
                errors.append(((values[tag][i]-goal)/sigma).square().mean())
        loss=torch.stack(errors).add(1).sqrt().mean()
        if free_swing:
            # The rapid swing reverses in the image as the landing knee bends.
            # Its measured path can differ substantially from the pose prior.
            loss=4*loss
        loss+=.15*(angles/.21).square().mean()+.65*(torch.diff(angles,n=2,dim=0)/.016).square().mean()
        loss+=.22*(shift[:,0]/.042).square().mean()+.15*(torch.diff(shift[:,1:7],n=2,dim=0)/.003).square().mean()
        if free_swing:
            loss+=((.001-nodes[:,4:7,2].amin(1)).clamp_min(0)/.0018).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        if it in (95,155,185):opt.param_groups[0]['lr']*=.45
    loc[np.ix_(ix,chain)]=pose.detach().cpu().numpy()
    dest=path.with_name(version+'.npz')
    binding='free_swing_reads_sha256' if free_swing else 'free_shoe_surface_reads_sha256'
    write_packet(dest,**dict(p,local_quaternion=make_quat(loc),free_shoe_surface_parent_sha256=_sha256(path),
                             **{binding:_sha256(reads)}))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'filmed_free_toe_and_runner',path=str(dest),parent=_sha256(path),rows=len(obs))
    return dest


def silhouette_position(reg,out,path,evidence,protected,version):
    """Seat isolated rigid boots between the measured opposing silhouette edges."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    from .programme_photo_motion import NORMALS
    from .programme_world_fit import calibration
    from .rebuild_exposure_body import moving_projection
    rec,pts,_,cam=calibration(reg);m=ProgrammeMotion(path);p=m.packet;scale=cam.info['metres_per_scene_unit']
    with np.load(evidence) as z:
        np.testing.assert_array_equal(pts,z['pts'])
        if _sha256(evidence)!=str(p['photo_motion_evidence_sha256']):raise ValueError('Different boot silhouette film')
        bounds=z['bounds'];weight=z['bound_weight'].copy();lines=z['steel'];steel_weight=z['steel_weight']
    n=len(pts);profile=equipment(p)[:,:14];raw=[];der=[]
    for k in range(0,n,128):
        ix=np.arange(k,min(k+128,n));tau=cam.readout_times(ix);ts=m.times[ix];cloud=[]
        for a in (-.5,0,.5):
            state=m(np.clip(ts+a*tau,m.times[0],m.times[-1]))
            ankle=state['joints'][:,[7,8]];r=state['rotations'][:,[7,8]]
            skin=ankle[:,:,None]+np.einsum('nfij,fvj->nfvi',r,profile)
            nodes=np.concatenate((skin,state['skates'][:,:,3:]),axis=2)
            cloud.append(nodes.reshape(len(ix),34,3)/scale)
            if a==0:
                _,J=cam.with_jacobian(ankle/scale,ix);der.extend(J/scale)
        raw.extend(moving_projection(cam,np.stack(cloud,1),ix)['uv'].reshape(len(ix),2,17,2))
    raw=np.asarray(raw);J=np.asarray(der);local=quat_matrices(p['local_quaternion'])
    j,r,gear,_=evaluate_fk(p['pelvis_world_m'],local,p,p['mount_local_m'])
    centre=j[:,[7,8]].copy()
    # Restrict the correction to resolved, separated boots. An uncertain
    # mask at a knee, in a crop, or on another boot cannot place the foot.
    spans=np.ptp(raw[:,:,:14],axis=2).max(2)
    sep=np.linalg.norm(raw[:,1,:14].mean(1)-raw[:,0,:14].mean(1),axis=1)
    weight*=np.clip((sep[:,None]/np.maximum(spans,10)-.70)/.65,0,1)
    avoid=np.zeros(n,bool)
    for a,b in protected:avoid|=(m.times>=a-.15)&(m.times<=b+.15)
    hull=(raw[:,:,:14]@NORMALS.T).max(2)
    rail=(raw[:,:,14:]@NORMALS.T).max(2)
    for s in (0,1):
        # A bound between leather and steel is already consistent with a
        # partial silver runner. It supplies no displacement in that direction.
        low=hull[:,s];high=np.maximum(low,rail[:,s]);e=bounds[:,s]-np.clip(bounds[:,s],low,high)
        good=(weight[:,s]>.30)&(np.abs(e).mean(1)<23)&~avoid
        normal=raw[:,s,16]-raw[:,s,14]
        normal=np.stack((-normal[:,1],normal[:,0]),axis=1);normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(1.)
        edge=(lines[:,s].mean(1)-raw[:,s,15])
        line_error=np.einsum('ni,ni->n',edge,normal)
        w=1/np.sqrt(1+(e/9)**2)
        strength=np.clip(steel_weight[:,s],0,1)*9
        S=np.einsum('ni,ij,ik->njk',w,NORMALS,NORMALS)+strength[:,None,None]*normal[:,:,None]*normal[:,None,:]
        rhs=(w*e)@NORMALS+strength[:,None]*normal*np.clip(line_error[:,None],-8,8)
        pixel=np.linalg.solve(S,rhs[:,:,None])[...,0]
        h=gear[:,s,3:,2].min(1)
        D=np.broadcast_to(np.eye(3),(n,3,3)).copy()
        D[:,2,2]=np.clip((h-.026)/.09,0,1)
        A=J[:,s]@D
        move=(D@np.linalg.solve(A.transpose(0,2,1)@A+np.eye(3)*125**2,
                               A.transpose(0,2,1)@pixel[:,:,None]))[...,0]
        move*=np.minimum(1,.038/np.maximum(1e-8,np.linalg.norm(move,axis=1)))[:,None]
        w0=np.where(good,weight[:,s],0.)
        correction=np.zeros_like(move)
        for shot in np.unique(cam.shot_ids):
            ix=np.flatnonzero(cam.shot_ids==shot);count=len(ix)
            diff=diags([1,-2,1],[0,1,2],shape=(count-2,count)).tocsr()
            gram=diags(w0[ix]+.09+3*avoid[ix])+35*(diff.T@diff)
            correction[ix]=spsolve(gram.tocsc(),w0[ix,None]*move[ix])
        # Fade in and out of named contacts, crossings, and filmed jump arcs.
        fade=1-maximum_filter1d(avoid.astype(float),3)
        correction*=np.minimum(fade,gaussian_filter1d(fade,3.5))[:,None]
        length=np.linalg.norm(j[:,4+s]-j[:,1+s],axis=1)+np.linalg.norm(j[:,7+s]-j[:,4+s],axis=1)
        slack=length-np.linalg.norm(j[:,7+s]-j[:,1+s],axis=1)
        correction*=np.clip(slack/.027,0,1)[:,None]
        centre[:,s]+=.85*correction
    root=p['pelvis_world_m'].copy()
    use=np.max(abs(centre-j[:,[7,8]]),axis=(1,2))>1.e-8
    root[use],local[use]=reseat(root[use],local[use],p,centre[use],r[use][:,[7,8]])
    dest=path.with_name(version+'.npz')
    write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=make_quat(local),boot_outline_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'source_boot_silhouette_position',path=str(dest),parent=_sha256(path),source=rec['source']['sha256'])
    return dest
