"""Joint world-frame refinement on the complete original programme timeline."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_camera import ProgrammeCamera
from .programme_seed import log, read_binding, write_packet
from .programme_skate_assembly import UPPER_MOTION_FIELDS, complete_equipment, upper_motion_fields
from .programme_world_motion import evaluate_fk, make_quat, read_events, shaped_body, world_root


_STATURE_FIELDS = ('stature_barefoot_m', 'stature_parent_sha256', 'stature_method')
_MASS_FIELDS = ('mass_ids', 'mass_fraction', 'mass_offsets', 'mass_inertia')
_SKATE_FIELDS = ('boot_shell_local_m', 'boot_anatomy_parent_sha256',
    'boot_anatomy_translation_m', 'boot_shaped_model_sha256', 'boot_ground_parent_sha256',
    'boot_volume_parent_sha256', 'boot_housing_parent_sha256', 'skate_mesh_local_m',
    'skate_mesh_faces', 'skate_mesh_parts', 'skate_mesh_regions', 'skate_upper_rings',
    'skate_dimensions_m', 'skate_dimensions_source_sha256', 'skate_seating_pose_sha256',
    'skate_cavity_local_m', 'skate_cavity_faces', 'skate_edge_local_m',
    'skate_mesh_binding', 'anatomical_skate_sections', 'upper_leather_profile', 'upper_socket_delta_m',
    'skate_upper_binding', 'skate_upper_foot_fit') + UPPER_MOTION_FIELDS


def source_inputs(out, names, pts, *, reassociate=False):
    packets=[];whole=[];boxes=[];curves=[];conf=[]
    for shot in names:
        revised=out/'subject_review'
        pixels=out
        if (revised/'full_local'/(shot+'.npz')).is_file():
            pixels=revised
        fit=pixels/'full_local'/(shot+'.npz')
        if not fit.exists():
            fit=out/(shot+'_smplx_skates_reviewed.npz')
        with np.load(fit) as z: packets.append(dict(z))
        folder=pixels/shot/'shoe_evidence'
        with np.load(folder/'wholebody.npz') as z:
            np.testing.assert_array_equal(z['pts'],packets[-1]['pts'])
            w=z['raw']
        with np.load(pixels/(shot+'_pixels.npz')) as z: boxes.append(z['boxes'])
        turned=revised/(shot+'_turned.npz')
        identities=revised/(shot+'_limbs.npz')
        flip=np.zeros(len(w),bool)
        if reassociate:
            with np.load(identities) as z:
                np.testing.assert_array_equal(z['pts'],packets[-1]['pts'])
                w=z['whole'];packets[-1]['raw_coco17']=z['raw'];flip=z['flip'][:,0]
        elif turned.is_file():
            from .programme_pose_evidence import combine
            with np.load(turned) as z:
                np.testing.assert_array_equal(z['pts'],packets[-1]['pts'])
                w=combine(z['raw'],boxes[-1],w)
        whole.append(w)
        tracks=json.loads((folder/'tracks.json').read_text(encoding='utf8'))['rows']
        np.testing.assert_array_equal([r['pts'] for r in tracks],packets[-1]['pts'])
        lines=np.zeros((len(w),2,5,2)); confidence=np.zeros((len(w),2))
        for i,row in enumerate(tracks):
            for f,track in enumerate(row['feet']):
                if track['status']=='not_located' or f not in track['navigation_labels']:
                    continue
                if flip[i]:f=1-f
                points=np.asarray(track['curve_uv'])
                landmarks=w[i,17+3*f:20+3*f]
                ankle=w[i,15+f]
                if not np.isfinite(landmarks).all() or min(landmarks[:,2])<.28:
                    continue
                mid=landmarks[:,:2].mean(0); distal=mid-ankle[:2]
                toward=points.mean(0)-mid
                if toward@distal < .12*(distal@distal):
                    continue
                other=w[i,20-3*f:23-3*f]
                if np.min(other[:,2])>.4 and np.linalg.norm(points.mean(0)-other[:,:2].mean(0)) < np.linalg.norm(toward)+2:
                    continue
                lines[i,f]=points[np.linspace(1,len(points)-2,5).astype(int)]
                confidence[i,f]=1. if track['status']=='tracked_candidate' else .24
        curves.append(lines);conf.append(confidence)
    def cat(key):return np.concatenate([z[key] for z in packets])
    np.testing.assert_array_equal(pts,cat('pts'))
    beta=packets[0]['betas'];mount=packets[0]['mount_local_m']
    for z in packets:
        np.testing.assert_allclose(beta,z['betas']);np.testing.assert_allclose(mount,z['mount_local_m'])
    n=len(pts)
    global_r=cat('camera_rotation').transpose(0,2,1)@Rotation.from_rotvec(cat('global_orient_incam')).as_matrix()
    body=Rotation.from_rotvec(cat('body_pose').reshape(-1,3)).as_matrix().reshape(n,21,3,3)
    tail=Rotation.from_rotvec(packets[0]['other_default_pose'].reshape(33,3)).as_matrix()
    local=np.concatenate([global_r[:,None],body,np.broadcast_to(tail,(n,33,3,3))],axis=1)
    return dict(p=cat('joint55_world_conditional_m')[:,0],local=local,raw=cat('raw_coco17'),
                whole=np.concatenate(whole),boxes=np.concatenate(boxes),lines=np.concatenate(curves),
                line_weight=np.concatenate(conf),beta=beta,mount=mount,reassociated=bool(reassociate))


def calibration(registration):
    record,pts,offsets,names=read_binding(registration)
    camera=ProgrammeCamera(registration.parents[4],dict(pts=pts,metres_per_scene_unit=1.),
                           np.repeat(names,np.diff(offsets)),record_path=registration)
    return record,pts,names,camera


def _read_world_packet(path, pts, record, *, resume=False):
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['pts'], pts)
        if str(archive['camera_sha256']) != record['camera']['sha256']:
            raise ValueError('Camera mismatch')
        keys = ('betas', 'mount_local_m')
        if resume:
            keys += ('pelvis_world_m', 'local_quaternion')
        if not resume or any(key in archive for key in _STATURE_FIELDS):
            required = _STATURE_FIELDS + _MASS_FIELDS + ('source_sha256', 'time_base', 'rest', 'parents')
            if not all(key in archive for key in required):
                raise ValueError('Stature packet must bind the timeline, barefoot stature, provenance and complete body geometry')
            keys += required
            keys += tuple(key for key in ('relative_mass_per_skate', 'body_scale') if key in archive)
        keys += tuple(key for key in _SKATE_FIELDS if key in archive)
        packet = {key: archive[key] for key in keys}
    return packet


def _stature_geometry(packet, record):
    from .body_prior import SMPLX_MODEL

    if (str(packet.get('source_sha256')) != record['source']['sha256']
            or not np.array_equal(packet.get('time_base'), [1, 12800])):
        raise ValueError('Stature packet does not belong to this original programme timeline')
    scale = np.asarray(packet.get('body_scale', 1.))
    if scale.shape != () or scale.dtype.kind not in 'fiu' or scale != 1.:
        raise ValueError('Stature must be represented by SMPL-X shape coefficients at unit body scale')
    height = np.asarray(packet['stature_barefoot_m'])
    digest = np.asarray(packet['stature_parent_sha256'])
    method = np.asarray(packet['stature_method'])
    if (height.shape != () or height.dtype.kind not in 'fiu' or not np.isfinite(height) or height <= 0
            or digest.shape != () or digest.dtype.kind != 'U' or len(str(digest)) != 64
            or any(c not in '0123456789abcdef' for c in str(digest))
            or method.shape != () or method.dtype.kind != 'U' or not str(method).strip()):
        raise ValueError('Invalid stature or missing stature provenance')

    beta, mount = packet['betas'], packet['mount_local_m']
    if (beta.shape != (10,) or mount.shape != (2, 6, 3)
            or not np.isfinite(beta).all() or not np.isfinite(mount).all()):
        raise ValueError('Invalid calibrated SMPL-X shape or rigid skate mount')
    with np.load(SMPLX_MODEL, allow_pickle=False) as model:
        vertices = model['v_template'] + np.einsum('vck,k->vc', model['shapedirs'][:, :, :10], beta)
        rest = model['J_regressor'] @ vertices
        parents = model['kintree_table'][0].astype(int)
        parents[0] = -1
    if not np.isclose(np.ptp(vertices[:, 1]), height, rtol=0., atol=1e-5):
        raise ValueError('Recorded stature differs from the unit-scale barefoot SMPL-X mesh')
    np.testing.assert_allclose(packet['rest'], rest, rtol=0., atol=1e-5)
    np.testing.assert_array_equal(packet['parents'], parents)

    shape = dict(rest=rest, parents=parents, **{key: packet[key] for key in _MASS_FIELDS})
    ids, fractions, offsets, inertia = (shape[key] for key in _MASS_FIELDS)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any((ids < 0) | (ids >= len(rest)))
            or fractions.shape != ids.shape or offsets.shape != (len(ids), 3)
            or inertia.shape != (len(ids), 3, 3) or not np.isfinite(offsets).all()
            or not np.isfinite(inertia).all() or np.any(fractions < 0)
            or not np.isclose(fractions.sum(), 1., rtol=0., atol=1e-8)):
        raise ValueError('Invalid calibrated body and skate mass model')
    if 'relative_mass_per_skate' in packet:
        relative = packet['relative_mass_per_skate']
        if (relative.shape != (2,) or not np.isfinite(relative).all() or np.any(relative <= 0)
                or not np.array_equal(ids[-2:], [7, 8])):
            raise ValueError('Invalid calibrated skate mass entries')
        shape['relative_mass_per_skate'] = relative
    equipment_fields = {key: packet[key] for key in _SKATE_FIELDS if key in packet}
    stature_fields = {key: packet[key] for key in _STATURE_FIELDS}
    return shape, equipment_fields, stature_fields


def curve_packet(p,local,data,shape,pts,rec):
    return dict(pts=pts,time_base=np.array([1,12800]),pelvis_world_m=p,local_quaternion=make_quat(local),
                mount_local_m=data['mount'],betas=data['beta'],source_sha256=rec['source']['sha256'],
                camera_sha256=rec['camera']['sha256'],source_limb_association=data['reassociated'],
                extended_source=bool(data.get('extended_source',False)),**data.get('view_binding',{}),
                **data.get('body_fields',{}),**shape)


def stable_rotations(local):
    # Sign-aligned local quaternions retain full turns of the world pelvis.
    q=make_quat(local)
    average=gaussian_filter1d(q,1.05,axis=0,mode='nearest')
    average/=np.linalg.norm(average,axis=-1,keepdims=True)
    return Rotation.from_quat(average.reshape(-1,4)).as_matrix().reshape(local.shape)


def fit(registration,out,events_path,materials,*,resume=None,epochs=90,articulated=False,version=None,turns=False,contours=False,tracked=False,physical=False,dynamic=False,barriers=False,touchup=False,wide_pose=False,view_evidence=None,stature_packet=None):
    from .body_prior import _upstream_runtime
    if turns and not articulated:
        raise ValueError('Turn reconstruction requires articulated initialization')
    if physical and not (resume and tracked and turns and contours):
        raise ValueError('Surface refinement requires a tracked, articulated, contour-conditioned parent')
    if dynamic and not physical:raise ValueError('Dynamics needs source and surface-conditioned inputs')
    if barriers and not dynamic:raise ValueError('Moving solids require same-state dynamics')
    if touchup and not barriers:raise ValueError('Local repair needs the native surface and motion observations')
    if wide_pose and not touchup:raise ValueError('Full-view refinement requires a reviewed trajectory')
    if view_evidence and not (resume and tracked and turns and contours and not touchup and version):
        raise ValueError('Source-view spin fit requires a named, tracked turn refinement')
    rec,pts,names,cam=calibration(registration)
    sec=pts/12800.; n=len(pts)
    parent = _read_world_packet(resume, pts, rec, resume=True) if resume else None
    if stature_packet and resume and Path(stature_packet).resolve() != Path(resume).resolve():
        raise ValueError('Resume from the calibrated parent itself to keep geometry and pose bound')
    calibrated = parent if parent and _STATURE_FIELDS[0] in parent else None
    if stature_packet and calibrated is None:
        calibrated = _read_world_packet(stature_packet, pts, rec)
    src=source_inputs(out,names,pts,reassociate=tracked)
    scale_status = 'uncalibrated'
    equipment_fields = {}
    stature_fields = {}
    if calibrated is None:
        shape=shaped_body(src['beta'])
        if parent is not None:
            np.testing.assert_allclose(parent['betas'],src['beta'])
            src['mount'] = parent['mount_local_m']
            equipment_fields = {key: parent[key] for key in _SKATE_FIELDS if key in parent}
    else:
        shape, equipment_fields, stature_fields = _stature_geometry(calibrated, rec)
        src['beta'], src['mount'] = calibrated['betas'], calibrated['mount_local_m']
        scale_status = 'stature_constrained'
    assembly = complete_equipment(dict(betas=src['beta'], rest=shape['rest'], mount_local_m=src['mount'], **equipment_fields))
    upper_motion_fields(assembly, n)
    equipment_fields = {key: assembly[key] for key in _SKATE_FIELDS if key in assembly}
    equipment = dict(mount_local_m=src['mount'], **equipment_fields)
    src['body_fields'] = dict(body_scale=1., body_scale_status=scale_status, **stature_fields, **equipment_fields)
    log(out, 'world_body_shape', body_scale_status=scale_status, skate_upper_binding=str(assembly['skate_upper_binding']),
        **{key: value.item() for key, value in stature_fields.items()})
    events=json.loads(events_path.read_text(encoding='utf8'))
    if 'relative_mass_per_skate' in shape:
        if ('relative_mass_per_skate' in events
                and not np.allclose(shape['relative_mass_per_skate'], events['relative_mass_per_skate'])):
            raise ValueError('Event skate mass conflicts with the calibrated mass model')
    elif dynamic or 'relative_mass_per_skate' in events:
        from .programme_world_stability import system_mass
        relative=float(events.get('relative_mass_per_skate',.02))
        if not np.isfinite(relative) or relative<=0:raise ValueError('Invalid skate mass relative to body mass')
        system_mass(shape,equipment,relative)
    if dynamic:
        from .programme_world_stability import glide,orient_for_gliding,glide_cost,momentum_cost,spin_reference,spin_cost
    if barriers:
        from .programme_world_contacts import solid_parts,solid_factor
        solids=solid_parts(dict(shape,betas=src['beta']),equipment)
    crop=np.zeros(n,bool)
    if physical:
        src['extended_source']=True
        for row in events.get('lower_body_crop',[]):
            a,b=row['range'];mask=(sec>=a)&(sec<=b);crop|=mask
            src['whole'][mask,15:23,2]=0;src['raw'][mask,15:17,2]=0
            hidden=mask&(sec<row['knees_below_until'])
            src['whole'][hidden,13:15,2]=0;src['raw'][hidden,13:15,2]=0;src['line_weight'][mask]=0
        # Confused distal markers often collapse onto the other limb in a high
        # free-leg position. Retain the separately visible knee and its silhouette.
        for obs in (src['whole'],src['raw']):
            size=(src['boxes'][:,2:]-src['boxes'][:,:2]).max(1)
            for pivot,tip in [(13,15),(7,9)]:
                diff=np.linalg.norm(obs[:,tip,:2]-obs[:,tip+1,:2],axis=1)
                lengths=np.linalg.norm(obs[:,tip:tip+2,:2]-obs[:,pivot:pivot+2,:2],axis=2)
                for side in (0,1):
                    wrong=(diff<.048*size)&(lengths[:,side]>1.62*lengths[:,1-side]+.05*size)
                    obs[wrong,tip+side,2]*=.025
                    if obs.shape[1]>17 and tip==15:obs[wrong,17+3*side:20+3*side,2]*=.025
    if contours:
        from .programme_mask_fit import load_fields,mesh_samples,make_factor
        fields=load_fields(out,names,pts,src['whole'],src['raw'],extended=physical)
        surface_samples=mesh_samples(src['beta'],shape['rest'])
        occluded = (cam.shot_ids == 's20') & (rec['programme_id'] == 'jin_shuxian_sp')
        for a,b in events.get('outline_occluded_ranges', []):
            occluded |= (sec >= a) & (sec <= b)
    scale=cam.info['metres_per_scene_unit']
    C=cam.midpoint['centre']*scale
    R=cam.midpoint['rotation']
    lens=np.stack([cam.midpoint[k] for k in ('fx','fy','cx','cy','k1','k2','p1','p2')],axis=-1)
    flight=read_events(events_path,rec['source']['sha256'])
    evidence=json.loads(materials.read_text(encoding='utf8'))
    if evidence['source_sha256']!=rec['source']['sha256']:raise ValueError('Material PTS source changed')
    # All clearly reassessed development measurements enter this refinement; checks are kept separate.
    named=evidence['samples']+evidence.get('reviewed_source',{}).get('additional',[])+evidence.get('full_fit',[])
    promoted={(s['pts'],s['foot']) for s in evidence.get('reviewed_source',{}).get('promote_to_fit',[])}
    named=[s for s in named if s.get('role')!='check' or (s['pts'],s['foot']) in promoted]
    anchor=np.zeros((n,2,5,2));anchor_w=np.zeros((n,2))
    for s in named:
        i=np.searchsorted(pts,s['pts']);f=['left','right'].index(s['foot'])
        if i>=n or pts[i]!=s['pts']:raise ValueError('Material source time outside programme')
        q=np.asarray(s['segment'])
        anchor[i,f]=np.linspace(q[0],q[-1],5);anchor_w[i,f]=1
    if tracked:
        with np.load(out/'subject_review'/'named_steel_flow.npz') as traced:
            np.testing.assert_array_equal(traced['pts'],pts)
            if str(traced['source_sha256'])!=rec['source']['sha256'] or str(traced['material_sha256'])!=_sha256(materials):
                raise ValueError('The traced steel segments belong to different source evidence')
            use=(anchor_w==0)&(traced['quality']>0)
            anchor[use]=traced['curve'][use]
            anchor_w[use]=traced['quality'][use]
    local=stable_rotations(src['local']);p=src['p'].copy()
    visible=((src['whole'][:,17:23,2]>.40)&(src['whole'][:,17:23,1]<1077)&
             (src['whole'][:,17:23,1]>2)).sum(1)>=2
    if parent is not None:
        p=parent['pelvis_world_m']
        local=Rotation.from_quat(parent['local_quaternion'].reshape(-1,4)).as_matrix().reshape(local.shape)
    if view_evidence:
        from .programme_pose_evidence import source_agreement
        from .programme_native_repair import rotating_boot,leg_start
        spin_notes=json.loads(view_evidence.read_text(encoding='utf8'))
        flow_file=out/'subject_review/free_boot_flow.npz'
        with np.load(flow_file) as z:
            np.testing.assert_array_equal(pts,z['pts'])
            if (str(z['source_sha256'])!=rec['source']['sha256'] or
                    str(z['evidence_sha256'])!=_sha256(view_evidence)):
                raise ValueError('Raised boot tracks belong to another source or reading')
            measured_foot,measured_quality,reading_radius=z['uv'],z['quality'],z['radius']
        with np.load(resume.with_name(resume.stem+'_phase.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts'])
            parent_phase=z['phase']
        jj,_,parent_gear,_=evaluate_fk(p,local,shape,src['mount'])
        flow=(measured_foot,measured_quality,reading_radius)
        target,trust=rotating_boot(cam,sec,p,jj,parent_gear,parent_phase,src['whole'],flow,spin_notes['spin_holds'])
        for shot in names:
            with np.load(out/'subject_review'/(shot+'_fullview.npz')) as z:
                if str(z['source_sha256'])!=rec['source']['sha256'] or str(z['events_sha256'])!=_sha256(events_path):
                    raise ValueError('Wide body observations belong to different source events')
        source_agreement(out,names,pts,src,resume,cam.project(target/scale,np.arange(n)),trust)
        for row in events.get('lower_body_crop',[]):
            a,b=row['range'];hidden=(sec>=a)&(sec<=b)
            src['whole'][hidden,15:23,2]=0
            src['whole'][hidden&(sec<row['knees_below_until']),13:15,2]=0
        src['view_binding']=dict(spin_materials_sha256=_sha256(view_evidence),
            spin_flow_sha256=_sha256(flow_file),wide_pose_parent_sha256=_sha256(resume))
    if touchup:
        with np.load(resume.parent/(resume.stem+'_phase.npz')) as z:
            np.testing.assert_array_equal(pts,z['pts']);phase=z['phase'];turn_w=z['weight']
        write_packet(resume.parent/(version+'_phase.npz'),pts=pts,phase=phase,weight=turn_w)
    elif articulated:
        from .programme_world_ik import initialize
        ref_j,_,_,_=evaluate_fk(p,local,shape,src['mount'])
        rotations=json.loads(events_path.read_text(encoding='utf8')).get('rotations',[]) if turns else []
        holds=spin_notes['spin_holds'] if view_evidence else (events.get('spin_holds',[]) if barriers else None)
        p2,r2,turn_w,phase=initialize(p,local,src,cam,shape,times=sec,events=rotations,holds=holds)
        ids=np.arange(len(p))
        joints=[16,17,18,19,20,21,1,2,4,5,7,8]
        old=cam.project(ref_j[:,joints]/scale,ids)
        new=cam.project(evaluate_fk(p2,r2,shape,src['mount'])[0][:,joints]/scale,ids)
        observed=src['whole'][:,5:17]
        vis=np.nan_to_num(observed[:,:,2])>.42
        vis&=(observed[:,:,1]<1075)&(observed[:,:,0]<1917)&(observed[:,:,0]>3)
        err0=np.where(vis,np.linalg.norm(old-observed[:,:,:2],axis=-1),0)
        err1=np.where(vis,np.linalg.norm(new-observed[:,:,:2],axis=-1),0)
        gain=(err0-err1).sum(1)/vis.sum(1).clip(1)
        mix=gaussian_filter1d(np.clip((gain+1.)/6,0,1),.9,mode='nearest')
        if physical:
            mix=gaussian_filter1d(np.clip((gain-3.)/9,0,1),.7,mode='nearest')
        if dynamic:mix=gaussian_filter1d(np.clip((gain-12.)/24,0,1),.8,mode='nearest')
        if turns:
            if not physical:mix=np.maximum(mix,turn_w)
            write_packet(out/'full_world'/((version or 'turn')+'_phase.npz'),pts=pts,phase=phase,weight=turn_w)
        swing=Rotation.from_matrix((local.transpose(0,1,3,2)@r2).reshape(-1,3,3)).as_rotvec().reshape(n,55,3)
        local=local@Rotation.from_rotvec((swing*mix[:,None,None]).reshape(-1,3)).as_matrix().reshape(local.shape)
        from .programme_world_ik import soften
        local=soften(local,1.15)
        p=p+(p2-p)*mix[:,None]
        measured_turn = np.zeros(n)
        if turns:
            for event in rotations:
                if not event.get('heading_readings'):
                    continue
                first,last=event['range']
                measured_turn[(sec>=first)&(sec<=last)]=turn_w[(sec>=first)&(sec<=last)]
            active=np.flatnonzero(measured_turn>0)
            if len(active):
                body,_,_,_=evaluate_fk(p[active],local[active],shape,src['mount'])
                across=body[:,16]-body[:,17]
                correction=np.angle(np.exp(1j*(phase[active]-np.arctan2(across[:,1],across[:,0]))))
                vertical=np.zeros((len(active),3))
                vertical[:,2]=correction*measured_turn[active]
                local[active,0]=Rotation.from_rotvec(vertical).as_matrix()@local[active,0]
        if barriers:
            filtered=soften(local,1.80)
            local[:,1:]=filtered[:,1:]
            with np.load(resume.parent/(resume.stem+'_phase.npz')) as parent_phase:
                previous=parent_phase['phase']
            _,_,skate,_=evaluate_fk(p,local,shape,src['mount'])
            for e in events.get('spin_holds',[]):
                a,b=e['range'];ids=np.flatnonzero((sec>=a)&(sec<=b)&np.isfinite(previous)&np.isfinite(phase))
                if not len(ids):continue
                delta=np.arctan2(np.sin(phase[ids]-previous[ids]),np.cos(phase[ids]-previous[ids]))
                adjust=.82*(1-mix[ids])*delta
                r=Rotation.from_rotvec(np.stack((0*adjust,0*adjust,adjust),1)).as_matrix()
                centre=skate[ids,0 if e['support']=='left' else 1,4]
                p[ids]=centre+(r@(p[ids]-centre)[:,:,None]).squeeze(-1)
                local[ids,0]=r@local[ids,0]
        log(out,'native_ray_articulation',frames=n,accepted=int((mix>.5).sum()))
    if tracked and not physical:
        from .programme_world_ik import soften
        # Release implausible inherited axial twists before refitting the entire chain.
        # A high leg can retain its full hip swing. Only twist about the long bone is bounded.
        def reduce_twist(joints,axis,limit):
            q=Rotation.from_matrix(local[:,joints].reshape(-1,3,3)).as_quat().reshape(n,len(joints),4)
            value=np.einsum('nki,ki->nk',q[:,:,:3],axis)
            twist=(2*np.arctan2(value,q[:,:,3])+np.pi)%(2*np.pi)-np.pi
            correction=(np.clip(twist,-limit,limit)-twist)[:,:,None]*axis[None]
            local[:,joints]=local[:,joints]@Rotation.from_rotvec(correction.reshape(-1,3)).as_matrix().reshape(n,len(joints),3,3)
        femur=shape['rest'][[4,5]]-shape['rest'][[1,2]]
        reduce_twist([1,2],femur/np.linalg.norm(femur,axis=1,keepdims=True),1.45)
        reduce_twist([7,8],np.broadcast_to([0.,1.,0.],(2,3)),1.21)
        for js,limit in [([7,8],1.95),([20,21],1.85)]:
            vec=Rotation.from_matrix(local[:,js].reshape(-1,3,3)).as_rotvec().reshape(n,len(js),3)
            vec*=np.minimum(1,limit/np.maximum(np.linalg.norm(vec,axis=-1,keepdims=True),1.e-8))
            local[:,js]=Rotation.from_rotvec(vec.reshape(-1,3)).as_matrix().reshape(n,len(js),3,3)
        local=soften(local,1.65)
    if physical:
        # In the opening close-up the unseen knees and skates continue below the
        # image. Reconstruct the stance and let the visible thighs take over as the camera widens.
        for row in ([] if dynamic else events.get('lower_body_crop',[])):
            a,b=row['range'];blend=np.clip((row['release_end']-sec)/(row['release_end']-b),0,1)*(sec>=a)
            for joint,angle in [(1,-.08),(2,-.08),(4,.16),(5,.16),(7,-.08),(8,-.08)]:
                desired=Rotation.from_rotvec([angle,0,0]).as_matrix()
                diff=Rotation.from_matrix(local[:,joint].transpose(0,2,1)@desired).as_rotvec()
                local[:,joint]=local[:,joint]@Rotation.from_rotvec(blend[:,None]*diff).as_matrix()
        from .programme_world_contacts import factor as contact_factor
        with np.load(resume.with_suffix('')/'surface_witnesses.npz') as z:
            if str(z['parameter_sha256'])!=_sha256(resume):raise ValueError('Wrong surface witness reference')
            witnesses=dict(z)
        with np.load(resume.with_suffix('')/'source_steel.npz') as z:
            np.testing.assert_array_equal(pts,z['pts'])
            if str(z['source_sha256'])!=rec['source']['sha256'] or str(z['parameter_sha256'])!=_sha256(resume):raise ValueError('Wrong source steel reference')
            measured_steel=z['curve'];measured_w=z['quality'];measured_w[crop]=0
    if barriers:
        def source_channel(filename, key):
            with np.load(resume.with_suffix('')/filename) as z:
                np.testing.assert_array_equal(pts,z['pts'])
                if str(z['source_sha256'])!=rec['source']['sha256'] or str(z['parameter_sha256'])!=_sha256(resume):
                    raise ValueError('Source trajectory mismatch in '+filename)
                weight=z['quality'];weight[crop]=0
                return z[key],weight
        fragment,fragment_w=source_channel('source_fragments.npz','curve')
        affine,flow_w=source_channel('source_boot_flow.npz','affine')
    if touchup:
        from .programme_native_repair import active_regions,flight_interiors,neighbourhood,rotating_boot,leg_start
        activity,failures=active_regions(resume,names,pts,witnesses,affine,flow_w,local,phase,turn_w)
        flight=flight_interiors(resume,flight)
        jump_zone=np.zeros(n,bool)
        for e in flight:
            a,b=e['takeoff'][0],e['landing'][1]
            jump_zone|=(sec>=a-.12)&(sec<=b+.14)
        jump_edit=neighbourhood(jump_zone)
        activity=np.maximum(activity,jump_edit)
        with np.load(out/'subject_review'/'free_boot_flow.npz') as z:
            np.testing.assert_array_equal(z['pts'],pts)
            if str(z['evidence_sha256'])!=_sha256(events_path):raise ValueError('Wrong free boot source reads')
            free_uv,free_conf,free_radius=z['uv'],z['quality'],z['radius']
        j,_,boots,_=evaluate_fk(p,local,shape,src['mount'])
        free_xyz,free_weight=rotating_boot(cam,sec,p,j,boots,phase,src['whole'],
                            (free_uv,free_conf,free_radius),events['spin_holds'])
        if wide_pose:
            from .programme_pose_evidence import source_agreement
            from .programme_knee_transport import adjust
            from .programme_native_repair import stable_turns
            source_agreement(out,names,pts,src,resume,cam.project(free_xyz/scale,np.arange(n)),free_weight)
            src['whole'][crop,15:23,2]=0
            for row in events.get('lower_body_crop',[]):
                src['whole'][crop&(sec<row['knees_below_until']),13:15,2]=0
            # Recover the affected 3D binding and the source-space knee before
            # fitting the surrounding joints. Rigid skates retain their pose.
            local=adjust(p,local,shape,src['mount'],cam,src)
            p,local,turn_goal,pivot_path,pivot_weight=stable_turns(p,local,shape,src['mount'],sec,phase,events['spin_holds'])
            activity=np.maximum(activity,pivot_weight.max(1))
            j,_,boots,_=evaluate_fk(p,local,shape,src['mount'])
            free_xyz,free_weight=rotating_boot(cam,sec,p,j,boots,phase,src['whole'],
                            (free_uv,free_conf,free_radius),events['spin_holds'])
            uvj=cam.project(j[:,[16,17,18,19,20,21,1,2,4,5,7,8]]/scale,np.arange(n))
            centres=src['whole'][:,5:17];other=src['raw'][:,5:17]
            length=(src['boxes'][:,2:]-src['boxes'][:,:2]).max(1)
            agrees=(np.linalg.norm(centres[:,:,:2]-other[:,:,:2],axis=2)<(.055*length[:,None]))&(centres[:,:,2]>.5)&(other[:,:,2]>.65)
            actual=np.linalg.norm(centres[:,:,:2]-uvj,axis=2)
            lost=np.any(agrees&(actual>np.maximum(17,.056*length[:,None])),axis=1)
            activity=np.maximum(activity,neighbourhood(lost))
        relative_free=free_xyz-p[:,None]
        local=leg_start(local,p,shape,src['mount'],free_xyz,free_weight)
        activity=np.maximum(activity,free_weight.max(1))
        uv_free=cam.project(free_xyz/scale,np.arange(n))
        parent_centre=cam.project(boots[:,:,:3].mean(2)/scale,np.arange(n))
        visible_length=np.linalg.norm(cam.project(boots[:,:,5]/scale,np.arange(n))-cam.project(boots[:,:,3]/scale,np.arange(n)),axis=2)
        displaced=np.linalg.norm(uv_free-parent_centre,axis=2)
        owned=np.exp(-.5*(displaced/np.maximum(13,.50*visible_length))**2)
        owned=1-free_weight*(1-owned)
        measured_w*=owned;fragment_w*=owned;flow_w*=owned
        for side in (0,1):
            high=free_weight[:,side]>.22
            for obs in (src['whole'],src['raw']):
                reliability=np.linalg.norm(obs[:,15+side,:2]-uv_free[:,side],axis=1)
                size=(src['boxes'][:,2:]-src['boxes'][:,:2]).max(1)
                wrong=high&(reliability>np.maximum(34,.105*size))
                obs[wrong,15+side,2]*=.035
                if obs.shape[1]>17:obs[wrong,17+3*side:20+3*side,2]*=.035
        log(out,'local_refit_source_support',native_centres=int((activity>.01).sum()),**failures)
    if view_evidence:
        before,_,initial_gear,_=evaluate_fk(p,local,shape,src['mount'])
        target,trust=rotating_boot(cam,sec,p,before,initial_gear,phase,src['whole'],flow,spin_notes['spin_holds'])
        local=leg_start(local,p,shape,src['mount'],target,trust)
        free_relative=target-p[:,None]
    rays=p-C; depth=np.linalg.norm(rays,axis=-1)
    sigma=depth/lens[:,0]*(1.8 if barriers else 3.2)
    j,g,gear,com=evaluate_fk(p,local,shape,src['mount'])
    if wide_pose:
        from .programme_native_repair import flight_target
        flight_com,flight_strength=flight_target(sec,com,cam,flight)
    glide_state=None
    if dynamic:
        slide,stations,velocity=glide(gear,p,sec,events)
        if not barriers:local=orient_for_gliding(local,g,gear,slide,velocity)
        j,g,gear,com=evaluate_fk(p,local,shape,src['mount'])
        glide_state=(slide,stations)
        spin=spin_reference(cam,src,dict(joints=j,skates=gear),phase,sec,events.get('spin_holds',[]))
    support=np.zeros(n)
    if contours:
        for event in json.loads(events_path.read_text(encoding='utf8'))['rotations']:
            if event['kind']=='spin':
                a,b=event['range'];support[(sec>=a)&(sec<=b)]=1
        for event in flight:
            a,b=event['takeoff'],event['landing']
            support[(sec>=a[0]-.30)&(sec<=a[0])]=1
            support[(sec>=b[1])&(sec<=b[1]+.32)]=1
            support[(sec>a[0])&(sec<b[1])]=0
    from .programme_knee_support import support_materials, observed_support, root_support, surface_z
    materials_3d, support_weights = [], []
    for key in ('knee_contacts', 'palm_support'):
        if events.get(key):
            materials_3d.extend(support_materials(src['beta'], shape['rest'], palms=key=='palm_support'))
            support_weights.append(observed_support(sec, events[key]))
    skin_weight = np.concatenate(support_weights, axis=1) if support_weights else None
    supported_skin = root_support(j, g, materials_3d, skin_weight) if materials_3d else None
    blades_off = np.zeros(n, bool)
    for first, last in events.get('blades_off_during_hand_support', []):
        blades_off |= (sec >= first) & (sec <= last)
    if not touchup:p=world_root(p,rays,sigma,gear,com,sec,flight,visible,support=support,glide_state=glide_state,knee_support=supported_skin,blades_off=blades_off)
    full=out/'full_world';full.mkdir(exist_ok=True)
    snapshot=full/('world_initialized.npz' if not resume else 'world_reinitialized.npz')
    if view_evidence:snapshot=full/(version+'_initial.npz')
    write_packet(snapshot,**curve_packet(p,local,src,shape,pts,rec))
    log(out,'world_programme_initialized',frames=n,shots=len(names),source_clock=[int(pts[0]),int(pts[-1])],
        flights=len(flight),visible_blade_candidates=int(np.count_nonzero(src['line_weight'])),path=str(snapshot))
    torch=_upstream_runtime()
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
    torch.set_grad_enabled(True)
    model=SmplxLiteCoco17().cuda().eval().requires_grad_(False)
    def T(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    def A(a):return a.detach().cpu().numpy()
    skin_tensors = [(indices.tolist(), T(offset), T(weight)) for indices, offset, weight in materials_3d]
    parents=shape['parents'];rest=T(shape['rest']);mount=T(src['mount'])
    levels=[[0]];order=[0]
    while len(order)<len(parents):
        children=[j for j in range(1,len(parents)) if parents[j] in levels[-1]]
        levels.append(children);order.extend(children)
    layers=[(child,[levels[k].index(parents[j]) for j in child]) for k,child in enumerate(levels[1:])]
    reorder=np.argsort(order).tolist()
    mass_ids=shape['mass_ids'].tolist();mass_w=T(shape['mass_fraction']);mass_offsets=T(shape['mass_offsets'])
    raw=src['raw']; whole=src['whole']
    hand=whole[:,91:133].reshape(n,2,21,3)
    def target(array):
        uv=array[...,:2]
        ok=np.isfinite(array).all(-1)&(uv[...,0]>2)&(uv[...,0]<1918)&(uv[...,1]>2)&(uv[...,1]<1078)
        return T(np.nan_to_num(uv)),T(np.where(ok & (array[...,2]>.25),array[...,2]**2,0))
    yolo,yw=target(raw);rt,rw=target(whole[:,:17])
    if turns:
        separation=(yolo-rt).norm(dim=-1)
        visibility=rw>.25
        size=T(np.maximum(src['boxes'][:,3]-src['boxes'][:,1],100))[:,None]
        yw*=torch.where(visibility & (separation>size*.12),.16,1.)
    fw=whole[:,17:23].reshape(n,2,3,3)
    shoeobs,shoew=target(np.stack([fw[:,:,:2].mean(2),fw[:,:,2]],axis=2))
    hand_order=[5,6,7,9,10,11,17,18,19,13,14,15,1,2,3,8,12,20,16,4]
    handobs,handw=target(hand[:,:,hand_order]);wrist,_=target(hand[:,:,0])
    if view_evidence:
        free_relative,free_weight,free_pixels,free_conf,free_sigma=map(T,
            (free_relative,trust,measured_foot,measured_quality,reading_radius))
    side_dist=np.linalg.norm(hand[:,:,0,:2]-whole[:,9:11,:2],axis=-1)
    size=np.maximum(src['boxes'][:,3]-src['boxes'][:,1],1)
    handw*=T(side_dist<np.maximum(18,.065*size[:,None]))[:,:,None]
    line=T(src['lines']);lw=T(src['line_weight']);marked=T(anchor);mw=T(anchor_w)
    if physical:
        profile=T(measured_steel);profile_weight=T(measured_w)
    if barriers:
        fragments,fragment_quality,motion,motion_quality=map(T,(fragment,fragment_w,affine,flow_w))
    if touchup:
        lifted,forms,centres_uv,centre_quality,tolerance=map(T,(relative_free,free_weight,free_uv,free_conf,free_radius))
    if wide_pose:fixed_turn,centreline,plant,airborne_com,airborne_certainty=map(T,(turn_goal,pivot_path,pivot_weight,flight_com,flight_strength))
    if dynamic:
        slide_w=T(slide);station_w=T(stations);inertia=T(shape['mass_inertia'])
        spin_targets,spin_weight,grips,straight=map(T,spin)
    flight_mask=np.zeros(n,bool)
    for event in flight:flight_mask|=(sec>=event['takeoff'][0]-.03)&(sec<=event['landing'][1]+.03)
    air=T(flight_mask | blades_off);beta=T(src['beta'])
    def kinematics(pos,rot):
        rot_levels=[rot[:,:1]];pos_levels=[pos[:,None]]
        for child,idx in layers:
            parent_rot=rot_levels[-1][:,idx];bp=rest[child]-rest[parents[child]]
            pos_levels.append(pos_levels[-1][:,idx]+(parent_rot@bp[:,:,None]).squeeze(-1))
            rot_levels.append(parent_rot@rot[:,child])
        joints=torch.cat(pos_levels,1)[:,reorder]; mats=torch.cat(rot_levels,1)[:,reorder]
        gear=joints[:,[7,8],None]+torch.einsum('nfij,fkj->nfki',mats[:,[7,8]],mount)
        centre=(joints[:,mass_ids]+(mats[:,mass_ids]@mass_offsets[:,:,None]).squeeze(-1))
        return joints,gear,(centre*mass_w[None,:,None]).sum(1),mats
    def robust(d,s):return (d.square().sum(-1)+s*s).sqrt()-s
    def weighted(loss,w):return (loss*w).sum()/w.sum().clamp_min(1)
    wsize=180;overlap=32
    qp=np.zeros((n,55,4));qpw=np.zeros(n); positions=np.zeros_like(p)
    refq=make_quat(local);base_path=full/((version or ('world_pass2' if resume else 'world_pass1'))+'.npz')
    for start in range(0,n,wsize-overlap):
        stop=min(n,start+wsize);sl=slice(start,stop);m=stop-start
        base=T(local[sl]);p0=T(p[sl]);rs=T(R[sl]);cs=T(C[sl]);optics=T(lens[sl])
        skin_terms = []
        for side, material in enumerate(skin_tensors):
            rows = np.flatnonzero(skin_weight[sl, side] > 0)
            if len(rows):
                skin_terms.append((rows.tolist(), material, T(skin_weight[sl, side][rows])))
        def project(x):
            campts=torch.einsum('nij,nvj->nvi',rs,x-cs[:,None])
            xx,yy=(campts[:,:,:2]/campts[:,:,2:].clamp(min=.1)).unbind(-1)
            fx,fy,cx,cy,k1,k2,p1,p2=optics[:,:,None].unbind(1);r=xx*xx+yy*yy
            rad=1+r*(k1+r*k2)
            return torch.stack([fx*(xx*rad+2*p1*xx*yy+p2*(r+2*xx*xx))+cx,
                                fy*(yy*rad+p1*(r+2*yy*yy)+2*p2*xx*yy)+cy],-1)
        if contours:
            surface,outline=make_factor(fields,sl,shape,equipment,project,T,surface_samples,occluded)
        if physical:resolve_contact=contact_factor(witnesses,start,stop,T)
        if dynamic:
            intervals=[np.flatnonzero((sec[sl]>=e['takeoff'][1])&(sec[sl]<=e['landing'][0])) for e in flight]
            intervals=[ix for ix in intervals if len(ix)>=6]
        def readout_correction(coords):
            static=A(coords).astype(float)/scale
            if not dynamic:return T(cam.project(static,native_frames))-project(coords)
            from .rebuild_exposure_body import moving_projection
            tau=cam.readout_times(native_frames)
            sweep=np.gradient(static,.02,axis=0)*tau[:,None,None]*.5
            moving=np.stack((static-sweep,static,static+sweep),1)
            return T(moving_projection(cam,moving,native_frames)['uv'])-project(coords)
        # Pose-dependent COCO surface regressors are refreshed during fitting.
        mapping=[15,15,15,15,15,16,17,18,19,20,21,1,2,4,5,7,8]
        native_frames=np.arange(start,stop)
        def attachments(rot,pos,joints):
            rotvec=matrix_to_axis_angle(rot[:,:22])
            exact=model(rotvec[:,1:].reshape(m,63),beta,rotvec[:,0],pos-rest[0])
            gj=[rot[:,0]]
            for k in range(1,22):gj.append(gj[parents[k]]@rot[:,k])
            return (torch.stack(gj,1)[:,mapping].transpose(-1,-2)@(exact-joints[:,mapping])[:,:,:,None]).squeeze(-1)
        def forward(rot,pos,attach):
            joints,skate,centre,gj=kinematics(pos,rot)
            coco=joints[:,mapping]+(gj[:,mapping]@attach[:,:,:,None]).squeeze(-1)
            fingers=joints[:,25:].reshape(m,2,5,3,3)
            tip=fingers[:,:,:,-1]+.72*(fingers[:,:,:,-1]-fingers[:,:,:,-2])
            pts3=torch.cat([coco,skate.flatten(1,2),fingers.reshape(m,30,3),tip.reshape(m,10,3)],1)
            if contours:pts3=torch.cat((pts3,surface(joints,gj)),1)
            return joints,skate,centre,pts3,gj
        with torch.no_grad():
            j0,_,_,g0=kinematics(p0,base)
            if barriers:
                solid_cost=solid_factor(solids,j0,g0,T)
                head=np.arctan2(A(j0[:,16,1]-j0[:,17,1]),A(j0[:,16,0]-j0[:,17,0]))
                heading=gaussian_filter1d(np.unwrap(head),2.)
                heading=np.where(np.isfinite(phase[sl])&(turn_w[sl]>.1),phase[sl],heading)
                reference=T(Rotation.from_rotvec(np.stack((0*heading,0*heading,-heading),1)).as_matrix())
            attach=attachments(base,p0,j0)
            _,_,com0,x,_=forward(base,p0,attach)
            rolling=readout_correction(x)
            if touchup:
                parent_uv=project(x)+rolling
                parent_boot=parent_uv[:,17:29].reshape(m,2,6,2)
                support_edit=T(activity[sl])
        # Native times own the unknowns, no cut or window may jump independently.
        if tracked:
            from scipy.interpolate import BSpline
            knots=np.r_[np.zeros(4),np.arange(3,m-1,3),np.full(4,m-1)]
            design=T(BSpline.design_matrix(np.arange(m),knots,3).toarray())
        else:design=None
        count=m if design is None else design.shape[1]
        delta_knots=torch.zeros(count,55,3,device='cuda',requires_grad=True)
        shift_knots=torch.zeros(count,3,device='cuda',requires_grad=True)
        opt=torch.optim.Adam([delta_knots,shift_knots],lr=.008);best=np.inf
        for it in range(epochs+1):
            delta=delta_knots if design is None else (design@delta_knots.reshape(count,-1)).reshape(m,55,3)
            shift=shift_knots if design is None else design@shift_knots
            if touchup:
                delta=delta*support_edit[:,None,None]
                shift=shift*support_edit[:,None]
            rot=base@axis_angle_to_matrix(delta)
            pos=p0+.22*shift
            joints,skate,centre,x,global_rot=forward(rot,pos,attach)
            if it in (epochs//2,epochs):
                with torch.no_grad():
                    attach=attachments(rot,pos,joints)
                    _,_,_,xc,_=forward(rot,pos,attach)
                    rolling=readout_correction(xc)
                joints,skate,centre,x,global_rot=forward(rot,pos,attach)
            uv=project(x)+rolling;body=uv[:,:17];boot=uv[:,17:29].reshape(m,2,6,2)
            # Heavy-tailed losses keep a crossing or erroneous detector limb local.
            bc=weighted(robust(body-yolo[sl],5),yw[sl])+weighted(robust(body-rt[sl],4),rw[sl])
            shoe=weighted(robust(boot[:,:,1:3]-shoeobs[sl],4),shoew[sl])
            def rail(q,w):
                a=boot[:,:,None,3:5];d=boot[:,:,None,4:6]-a
                v=q[:,:,:,None]-a
                t=((v*d).sum(-1)/d.square().sum(-1).clamp_min(.01)).clamp(0,1)
                dist=(v-t[...,None]*d).square().sum(-1).amin(-1).add(.01).sqrt().mean(-1)
                return weighted(9*torch.log1p(dist/9),w)
            blade=rail(line[sl],lw[sl])+(2 if tracked else 1)*rail(marked[sl],mw[sl])
            if physical:blade+=1.25*rail(profile[sl],profile_weight[sl])
            hpred=torch.cat([uv[:,29:59].reshape(m,2,15,2),uv[:,59:69].reshape(m,2,5,2)],2)
            hand_error=hpred-handobs[sl]-(body[:,9:11]-wrist[sl])[:,:,None]
            hands=weighted(robust(hand_error,3),handw[sl])
            # Penalise absolute angular acceleration rather than fast steady rotation.
            increments=rot[:-1].transpose(-1,-2)@rot[1:]
            ang=(increments[1:]-increments[:-1]).square().sum((-2,-1))
            temporal=(135 if articulated else 35)*ang[:,:22].mean()+7*ang[:,25:].mean()
            accel=(pos[2:]-2*pos[1:-1]+pos[:-2]).norm(dim=-1)
            temporal+=360*accel.mean()
            sa=skate[2:]-2*skate[1:-1]+skate[:-2]
            temporal+=(240 if articulated else 100)*sa[:,:,-3:].norm(dim=-1).mean()
            if articulated:
                world_acc=joints[2:,:22]-2*joints[1:-1,:22]+joints[:-2,:22]
                temporal+=130*world_acc.norm(dim=-1).mean()
            knee=rot[:,[4,5]]
            flex=torch.atan2(knee[:,:,2,1],knee[:,:,1,1])
            anatomy=160*torch.relu(-flex-.04).square().mean()+70*torch.relu(knee[:,:,0,1].abs()-.30).square().mean()
            if tracked:
                ankle_angle=matrix_to_axis_angle(rot[:,[7,8]]).norm(dim=-1)
                wrist_angle=matrix_to_axis_angle(rot[:,[20,21]]).norm(dim=-1)
                anatomy+=180*torch.relu(ankle_angle-1.95).square().mean()+80*torch.relu(wrist_angle-1.85).square().mean()
                anatomy+=100*torch.relu(flex-2.85).square().mean()
            if physical:
                anatomy+=resolve_contact(joints,global_rot)
                cutoff=T(crop[sl])[:,None,None]
                anatomy+=.65*weighted(torch.relu(1085-boot[:,:,:,1]),cutoff.expand(-1,2,6))
                for e in events.get('landing_support',[]):
                    a,b=e['range'];right=0 if e['side']=='left' else 1;left=1-right
                    standing=T(np.clip((sec[sl]-a+.05)/.05,0,1)*np.clip((b+.05-sec[sl])/.05,0,1))
                    h=skate[:,:,3:,2].amin(2)
                    anatomy+=250*weighted(torch.relu(abs(h[:,right])-.045),standing)
                    anatomy+=110*weighted(torch.relu(h[:,right]-h[:,left]),standing)
            # Sample both leg shafts at corresponding and different heights in 3D.
            faxis=T(np.linspace(.12,.94,7))[None,None,:,None]
            leg=joints[:,[1,2],None]*(1-faxis)+joints[:,[4,5],None]*faxis
            shin=joints[:,[4,5],None]*(1-faxis)+joints[:,[7,8],None]*faxis
            pair=torch.cat([leg,shin],2)
            sep=torch.cdist(pair[:,0],pair[:,1]); radii=T(np.r_[np.linspace(.072,.045,7),np.linspace(.044,.029,7)])
            anatomy+=1800*(radii[:,None]+radii[None,:]-sep).clamp_min(0).square().sum((1,2)).mean()
            height=skate[:,:,3:,2].amin((1,2))
            ice=35*torch.relu(-height-.04).mean()+12*((height.abs()-.045).clamp_min(0).clamp_max(.16)*(1-air[sl])).mean()
            for rows, material, confidence in skin_terms:
                clearance = surface_z(joints[rows], global_rot[rows], material)
                ice += 190 * (confidence * torch.relu(clearance.abs() - .02)).sum() / m
            if contours:
                ice+=150*(torch.relu(height.abs()-.045)*T(support[sl])).mean()
            comloss=110*(centre-com0).norm(dim=-1).mean()
            pose_prior=10*delta[:,:22].square().mean()+6*delta[:,25:].square().mean()+5*shift.square().mean()
            if turns:
                strength=T(turn_w[sl])
                ref=base[:,0].transpose(-1,-2)@rot[:,0]
                pose_prior+=30*weighted((ref-torch.eye(3,device='cuda')).square().sum((-2,-1)),strength)
                if np.any(measured_turn[sl]):
                    axis=joints[:,16,:2]-joints[:,17,:2]
                    axis=axis/axis.norm(dim=1,keepdim=True).clamp_min(.01)
                    theta=T(np.nan_to_num(phase[sl]))
                    desired=torch.stack((theta.cos(),theta.sin()),dim=1)
                    # Soft angular tolerance reflects the breadth of a view
                    # judged front-on or back-on from the costume.
                    pose_prior+=85*weighted(torch.relu(.94-(axis*desired).sum(1)),T(measured_turn[sl]))
                inverse=T(Rotation.from_rotvec(np.column_stack((np.zeros(m),np.zeros(m),-np.nan_to_num(phase[sl])))).as_matrix())
                rotating=(inverse[:,None]@(joints[:,:22]-pos[:,None])[:,:,:,None]).squeeze(-1)
                dt2=rotating[2:]-2*rotating[1:-1]+rotating[:-2]
                temporal+=390*weighted(dt2.norm(dim=-1).mean(1),strength[1:-1]*strength[2:]*strength[:-2])
            loss=bc+.95*shoe+2.5*blade+.55*hands+temporal+anatomy+ice+comloss+pose_prior
            if view_evidence:
                free_err=(skate[:,:,:3].mean(2)-pos[:,None]-free_relative[sl]).norm(dim=2)
                loss+=130*weighted(torch.relu(free_err-.045),free_weight[sl])
                seen=(boot[:,:,:3].mean(2)-free_pixels[sl]).norm(dim=2)
                loss+=8*weighted(torch.relu(seen-.65*free_sigma[sl]),free_conf[sl])
                bottom=skate[:,:,3:,2].amin(2)
                loss+=260*weighted(torch.relu(bottom.abs()-.025),free_weight[sl].flip(1))
            if dynamic:
                loss+=glide_cost(skate,slide_w[sl],station_w[sl],.02)
                loss+=momentum_cost(joints,global_rot,mass_ids,mass_offsets,mass_w,inertia,intervals)
                loss+=spin_cost(joints,skate,spin_targets[sl],spin_weight[sl],grips[sl],straight[sl])
            if barriers:
                loss+=solid_cost(joints,global_rot)
                # Transport all six material points by the measured movement of
                # the native boot texture. No flow pair spans a camera cut.
                transform=motion[sl][:-1]
                next_boot=torch.einsum('mfij,mfkj->mfki',transform[:,:,:,:2],boot[:-1])+transform[:,:,:,2][:,:,None,:]
                loss+=2.6*weighted(robust(boot[1:]-next_boot,1.5),motion_quality[sl][:-1,:,None].expand(-1,-1,6))
                loss+=3.5*rail(fragments[sl],fragment_quality[sl])+.6*rail(profile[sl],profile_weight[sl])
                loss+=.50*bc+.65*shoe
                co=(reference[:,None,None]@(skate[:,:,3:]-pos[:,None,None])[:,:,:,:,None]).squeeze(-1)
                curvature=co[2:]-2*co[1:-1]+co[:-2]
                # A steady turn keeps its centripetal acceleration. These residuals act
                # on changes in the athlete's rotating frame, including the off-ice boot.
                magnitude=curvature.norm(dim=-1)
                jerk=(curvature[1:]-curvature[:-1]).norm(dim=-1)
                loss+=420*torch.relu(magnitude-.014).mean()+530*torch.relu(jerk-.010).mean()
                loss+=3500*torch.relu(magnitude-.045).square().mean()
            if touchup:
                # A collision repair may use depth or a coupled hip and ankle
                # rotation without moving a correctly observed material line.
                loss+=2.2*resolve_contact(joints,global_rot)+.8*solid_cost(joints,global_rot)
                body_drift=(body-parent_uv[:,:17]).norm(dim=-1)
                boot_drift=(boot-parent_boot).norm(dim=-1)
                loss+=1.45*torch.relu(body_drift-3.).mean()
                loss+=2.7*(torch.relu(boot_drift-2.2)*(1-forms[sl,:,None])).mean()
                reference_error=(skate[:,:,:3].mean(2)-pos[:,None]-lifted[sl]).norm(dim=2)
                loss+=600*weighted(torch.relu(reference_error-.028),forms[sl])
                direct=(boot[:,:,:3].mean(2)-centres_uv[sl]).norm(dim=2)
                loss+=12*weighted(torch.relu(direct-.55*tolerance[sl]),centre_quality[sl])
                ground=skate[:,:,3:,2].amin(2).abs()
                loss+=270*weighted(torch.relu(ground-.058),forms[sl].flip(1))
                loss+=860*torch.relu(jerk-.009).mean()+10800*torch.relu(magnitude-.032).square().mean()
                loss+=45*delta[:,:22].square().mean()+290*shift.square().mean()
            if wide_pose:
                planted=plant[sl];turning=planted.amax(1)
                error=matrix_to_axis_angle(fixed_turn[sl].transpose(1,2)@global_rot[:,0])
                spin_acc=error[2:]-2*error[1:-1]+error[:-2]
                loss+=72*weighted(robust(error,.060),turning)+920*weighted(robust(spin_acc,.016),turning[1:-1])
                rail_nodes=skate[:,:,3:];station=torch.softmax(-rail_nodes[:,:,:,2]/.025,dim=2)
                point=(rail_nodes*station[:,:,:,None]).sum(2)
                dist=(point-centreline[sl]).norm(dim=2)
                loss+=215*weighted(torch.relu(dist-.055),planted)
                straightness=torch.acos(knee[:,:,0,0].clamp(-.999999,.999999))
                loss+=2500*torch.relu(straightness-.38).square().mean()+2000*torch.relu(-flex-.055).square().mean()
                loss+=820*weighted(robust(centre-airborne_com[sl],.013),airborne_certainty[sl])
            if contours:loss+=(3.3 if barriers else 2.7)*outline(x[:,69:],rolling[:,69:])
            value=float(loss.detach())
            if not np.isfinite(value):raise ValueError(f'Nonfinite fit at {sec[start]}')
            if value<best or it==0:
                best=value;bestR=A(rot).copy();bestP=A(pos).copy()
            if it in (0,epochs//2,epochs):
                log(out,'world_joint_step',frames=m,start_pts=int(pts[start]),iteration=it,objective=value,
                    best=best,body=float(bc.detach()),skate=float(shoe.detach()),blade=float(blade.detach()),
                    hand=float(hands.detach()),temporal=float(temporal.detach()),anatomy=float(anatomy.detach()),
                    ice=float(ice.detach()))
            if it==epochs:break
            opt.zero_grad();loss.backward();opt.step()
            if it==2*epochs//3:opt.param_groups[0]['lr']*=.36
        weight=np.ones(m)
        if start:weight[:min(overlap,m)]=np.linspace(0,1,min(overlap,m)+2)[1:-1]
        if stop<n:weight[-overlap:]=np.linspace(1,0,overlap+2)[1:-1]
        q=make_quat(bestR);q*=np.where((q*refq[sl]).sum(-1)<0,-1.,1.)[...,None]
        qp[sl]+=q*weight[:,None,None];positions[sl]+=bestP*weight[:,None];qpw[sl]+=weight
        if stop==n:break
    local=Rotation.from_quat(qp.reshape(-1,4)).as_matrix().reshape(local.shape)
    p=positions/qpw[:,None]
    j,g,gear,com=evaluate_fk(p,local,shape,src['mount'])
    if materials_3d:
        supported_skin = root_support(j, g, materials_3d, skin_weight)
    adjusted=world_root(p,p-C,sigma*(.62 if wide_pose else 1),gear,com,sec,flight,visible,support=support,glide_state=glide_state,knee_support=supported_skin,blades_off=blades_off)
    if wide_pose:
        # A world-depth correction may be warranted without an image shift.
        # Bound the final transverse change after the last joint/pixel solve.
        ray=p-C;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
        disp=adjusted-p;along=(disp*ray).sum(1)[:,None]*ray;across=disp-along
        soft_limit=1.9*np.linalg.norm(p-C,axis=1)/lens[:,0]
        adjusted=p+along+across*np.minimum(1.,soft_limit/np.linalg.norm(across,axis=1).clip(.0001))[:,None]
    p=p+(adjusted-p)*jump_edit[:,None] if touchup else adjusted
    if wide_pose:local=adjust(p,local,shape,src['mount'],cam,src)
    write_packet(base_path,**curve_packet(p,local,src,shape,pts,rec))
    log(out,'world_pass_complete',frames=n,path=str(base_path),sha256=_sha256(base_path))
    return base_path


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('registration','out','events','materials'):cli.add_argument(arg,type=Path)
    cli.add_argument('--resume',type=Path);cli.add_argument('--epochs',type=int,default=90)
    cli.add_argument('--version')
    cli.add_argument('--view-evidence',type=Path)
    cli.add_argument('--stature-packet', type=Path, help='Calibrated programme NPZ for a fresh source fit. A calibrated resume inherits its own shape.')
    for mode in ('articulated','turns','contours','tracked','physical','dynamic','barriers','touchup','wide_pose'):
        cli.add_argument('--'+mode,action='store_true')
    a=cli.parse_args()
    fit(a.registration.resolve(),a.out.resolve(),a.events.resolve(),a.materials.resolve(),
        resume=a.resume.resolve() if a.resume else None,epochs=a.epochs,version=a.version,
        articulated=a.articulated,turns=a.turns,contours=a.contours,tracked=a.tracked,physical=a.physical,dynamic=a.dynamic,barriers=a.barriers,touchup=a.touchup,wide_pose=a.wide_pose,
        view_evidence=a.view_evidence,stature_packet=a.stature_packet)
