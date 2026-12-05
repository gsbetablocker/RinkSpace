"""Reproject the registered function and measure source and world residuals over every exposure."""
import json
from pathlib import Path

import numpy as np

from .action_clip_input import _sha256
from .programme_seed import write_packet
from .programme_subject_evidence import load as load_subject_evidence
from .programme_world_fit import calibration, source_inputs
from .programme_world_flight import dynamics, registered_event
from .programme_world_motion import ProgrammeMotion, read_events


def distribution(values):
    a=np.asarray(values)
    a=a[np.isfinite(a)]
    if not len(a): return dict(n=0)
    return dict(n=len(a), **{key:round(float(v),4) for key,v in
                            zip(('median','p90','p99','max'),np.percentile(a,[50,90,99,100]))})


def segment_error(nodes,points):
    start=nodes[...,:-1,:][...,None,:,:]
    delta=np.diff(nodes,axis=-2)[...,None,:,:]
    ray=points[...,None,:]-start
    t=np.clip((delta*ray).sum(-1)/np.maximum((delta**2).sum(-1),1.e-8),0,1)
    return np.linalg.norm(ray-t[...,None]*delta,axis=-1).min(-1).mean(-1)


def source_checks(detail,materials,body_hash,source_hash,*,filename='whole_source_checks.json',role=None):
    from scipy.optimize import linear_sum_assignment
    readings=json.loads(materials.read_text(encoding='utf8'))
    if readings['source_sha256']!=source_hash:raise ValueError('Wrong independent source readings')
    audit_file=detail/'audit.json'
    if audit_file.is_file() and json.loads(audit_file.read_text(encoding='utf8'))['parameter_sha256']!=body_hash:
        raise ValueError('The native projections belong to a different motion')
    rows=[]
    for row in readings['samples']:
        if role is not None and row.get('role')!=role:continue
        with np.load(detail/(row['shot']+'.npz')) as z:
            if str(z['source_sha256'])!=source_hash or ('parameter_sha256' in z and str(z['parameter_sha256'])!=body_hash):
                raise ValueError('The source-reading exposure belongs to a different film or motion')
            i=np.searchsorted(z['pts'],row['pts'])
            if i>=len(z['pts']) or z['pts'][i]!=row['pts']:raise ValueError('Missing original exposure')
            for kind,nodes in [('boot_centres',z['skate6_uv'][i,:,:3].mean(1)),('wrists',z['joint55_uv'][i,[20,21]])]:
                if not row.get(kind):continue
                distances=np.linalg.norm(np.asarray(row[kind])[:,None]-nodes,axis=2)
                if kind=='boot_centres' and 'feet' in row:
                    b=[('left','right').index(foot) for foot in row['feet']]
                    if len(b)!=len(distances) or len(set(b))!=len(b):
                        raise ValueError('Named shoes must assign exactly one side to each visible point')
                    a=range(len(b))
                else:
                    a,b=linear_sum_assignment(distances)
                rows.extend(dict(shot=row['shot'],pts=row['pts'],role=kind,source_xy=row[kind][u],
                                 model_index=int(v),error_px=float(distances[u,v])) for u,v in zip(a,b))
    summary={kind:distribution([v['error_px'] for v in rows if v['role']==kind]) for kind in ('boot_centres','wrists')}
    result=dict(parameter_sha256=body_hash,source_sha256=source_hash,reads_sha256=_sha256(materials),
                assignment='Use named sides when supplied. Other points use closest one-to-one visible image locations.',summary=summary,samples=rows)
    if role is not None:result['observation_role']=role
    (detail/filename).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return summary


def named_leg_sections(reference, candidate, readings):
    """Check anatomical side and horizontal leg position on photographed cross sections."""
    from .programme_world_player import dump

    notes = json.loads(readings.read_text(encoding='utf8'))
    digest = _sha256(readings)
    with np.load(candidate) as motion:
        if str(motion['opening_side_reads_sha256']) != digest:
            raise ValueError('Leg sections belong to different motion evidence')
        np.testing.assert_array_equal(motion['time_base'], notes['time_base'])
    result = dict(parameter_sha256=_sha256(candidate), reference_sha256=_sha256(reference),
                  source_sha256=notes['source_sha256'], reads_sha256=digest, reads=str(readings))
    for label, path in [('before', reference), ('after', candidate)]:
        errors, reversed_pts, steel = [], [], []
        projected = path.with_suffix('') / (notes['shot'] + '.npz')
        audit = json.loads((projected.parent / 'audit.json').read_text(encoding='utf8'))
        expected = result['reference_sha256' if label == 'before' else 'parameter_sha256']
        with np.load(projected) as data:
            if (str(data['source_sha256']) != notes['source_sha256'] or audit['parameter_sha256'] != expected
                    or str(data.get('parameter_sha256', expected)) != expected):
                raise ValueError('Leg projections belong to different footage or parameters')
            pts, joints, boots = data['pts'], data['joint55_uv'], data['skate6_uv']
        for row in notes['rows']:
            i = np.searchsorted(pts, row['pts'])
            if i == len(pts) or pts[i] != row['pts']:
                raise ValueError('Missing original exposure for leg sections')
            hip, knee, ankle = joints[i, 1:3], joints[i, 4:6], joints[i, 7:9]
            wrong_order = []
            for y, left0, left1, right0, right1 in row['sections']:
                target = np.array([(left0 + left1) / 2, (right0 + right1) / 2])
                limb = np.where((y >= knee[:, 1])[:, None], ankle, hip) - knee
                dy = np.where(abs(limb[:, 1]) > 1, limb[:, 1], 1.)
                x = knee[:, 0] + np.clip((y - knee[:, 1]) / dy, -.15, 1.15) * limb[:, 0]
                wrong_order.append((x[0] - x[1]) * (target[0] - target[1]) <= 0)
                if row['role'] == 'check':
                    errors.extend(abs(x - target))
            if np.mean(wrong_order) > .5:
                reversed_pts.append(row['pts'])
        for row in notes['steel']:
            if row['role'] != 'check':
                continue
            i = np.searchsorted(pts, row['pts'])
            if i == len(pts) or pts[i] != row['pts']:
                raise ValueError('Missing original exposure for visible opening blades')
            for side, name in enumerate(('left', 'right')):
                if row[name]:
                    steel.append(float(segment_error(boots[i, side, 3:], np.asarray(row[name]))))
        result[label] = dict(frames=len(notes['rows']), reversed_pts=reversed_pts,
                             heldout_horizontal_px=distribution(errors), heldout_visible_steel_px=distribution(steel))
    dump(candidate.with_suffix('') / 'named_leg_sections.json', result)
    return result


def photographed_turn_points(reference, candidate, readings, binding, filename):
    """Check named points in the source exposure, keeping both feet's identities."""
    from .programme_world_player import dump

    notes = json.loads(readings.read_text(encoding='utf8'))
    digest = _sha256(readings)
    with np.load(candidate) as motion:
        if str(motion[binding]) != digest or str(motion['source_sha256']) != notes['source_sha256']:
            raise ValueError('Wrong source or named point readings')
        np.testing.assert_array_equal(motion['time_base'], notes['time_base'])
    result = dict(parameter_sha256=_sha256(candidate), reference_sha256=_sha256(reference),
                  source_sha256=notes['source_sha256'], reads_sha256=digest, readings=str(readings))
    for label, path in [('before', reference), ('after', candidate)]:
        folder = path.with_suffix('')
        audit = json.loads((folder / 'audit.json').read_text(encoding='utf8'))
        if audit['parameter_sha256'] != _sha256(path):
            raise ValueError('Native projections belong to a different pose')
        points = []
        with np.load(folder / (notes['shot'] + '.npz')) as data:
            if str(data['source_sha256']) != notes['source_sha256']:
                raise ValueError('Different source exposure series')
            clock, joints, skates = data['pts'], data['joint55_uv'], data['skate6_uv']
        for row in notes['rows']:
            i = np.searchsorted(clock, row['pts'])
            if i == len(clock) or clock[i] != row['pts']:
                raise ValueError('Missing named source exposure')
            lower = .12 * skates[i, 0, 0] + .44 * skates[i, 0, 1:3].sum(0)
            material = dict(head=joints[i, 15], left_wrist=joints[i, 20], free_knee=joints[i, 4], free_boot=lower,
                            left_knee=joints[i, 4], right_knee=joints[i, 5],
                            left=skates[i, 0, [3, 5]], right=skates[i, 1, [3, 5]])
            if 'shaft' in row:
                # The named support leg is upright in these photographed sections.
                # Intersect its two projected bones at the height of the source read.
                side = ('left', 'right').index(notes['support_side'])
                line = joints[i, np.array([1, 4, 7]) + side]
                if np.any(np.diff(line[:, 1]) <= 0):
                    raise ValueError('Projected support leg reverses on a standing section')
                for y, left, right in row['shaft']:
                    if not line[0, 1] <= y <= line[2, 1]:
                        raise ValueError('Measured section falls outside the projected leg')
                    x = np.interp(y, line[:, 1], line[:, 0])
                    points.append(dict(pts=row['pts'], role=row['role'], landmark='support_leg_x',
                                       errors_px=[abs(float(x) - (left + right) / 2)]))
            if 'visible_steel' in row:
                side = ('left', 'right').index(notes['free_side'])
                steel = skates[i, side, 3:]
                error = segment_error(steel, np.asarray(row['visible_steel']))
                points.append(dict(pts=row['pts'], role=row['role'], landmark='visible_steel',
                                   errors_px=[float(error)]))
            if 'visible_tip' in row:
                side = ('left', 'right').index(notes['free_side'])
                shoe = skates[i, side, 1:]
                material['visible_tip'] = shoe[shoe[:, 0].argmax()]
            for name in (key for key in material if key in row):
                errors = np.linalg.norm(material[name] - np.asarray(row[name]), axis=-1)
                points.append(dict(pts=row['pts'], role=row['role'], landmark=name,
                                   errors_px=np.atleast_1d(errors).tolist()))
        names = sorted({r['landmark'] for r in points})
        result[label] = dict(rows=points, heldout_px={
            name: distribution([e for r in points if r['role'] == 'check' and r['landmark'] == name
                                for e in r['errors_px']]) for name in names})
    dump(candidate.with_suffix('') / filename, result)
    return result


def near_ice_returns(reference, candidate, readings):
    """Compare source-visible rail fragments and blurred lower-boot extents at their native PTS."""
    from .programme_world_player import dump
    notes = json.loads(readings.read_text(encoding='utf8'))
    source = notes['source_sha256']
    digest = _sha256(readings)
    result = dict(source_sha256=source, reads_sha256=digest, readings=str(readings),
                  parameter_sha256=_sha256(candidate), reference_sha256=_sha256(reference))
    for name, path in [('before', reference), ('after', candidate)]:
        motion = ProgrammeMotion(path)
        if str(motion.packet['source_sha256']) != source:
            raise ValueError('Rail fragments refer to different footage')
        if name == 'after' and str(motion.packet['near_ice_returns_reads_sha256']) != digest:
            raise ValueError('Unbound source observations of the turning boots')
        np.testing.assert_array_equal(motion.packet['time_base'], notes['time_base'])
        clock, skates = [], []
        for shot in sorted(path.with_suffix('').glob('s[0-9][0-9].npz')):
            with np.load(shot) as frame:
                if str(frame['source_sha256']) != source:
                    raise ValueError('Wrong source in projected skate series')
                clock.extend(frame['pts'])
                skates.extend(frame['skate6_uv'][:, :, 3:])
        np.testing.assert_array_equal(clock, motion.packet['pts'])
        records = []
        for row in notes['rows']:
            index = np.searchsorted(clock, row['pts'])
            if index == len(clock) or clock[index] != row['pts']:
                raise ValueError('Missing photographed skate exposure')
            side = ('left', 'right').index(row['side'])
            rail = skates[index][side]
            ends = np.array(row['endpoints_or_box'])
            if row['mode'] == 'visible_segment':
                pixels = np.vstack([ends, ends.mean(axis=0)])
                error = segment_error(rail, pixels)
            elif row['mode'] == 'blur_extent':
                error = np.linalg.norm(.5*(rail.max(0)+rail.min(0))-ends.mean(axis=0))
            else:
                raise ValueError('Unknown skate visibility mode')
            records.append(dict(**row, source_s=float(motion.times[index]), error_px=float(error),
                                projected_height_px=float(np.ptp(rail[:,1]))))
        result[name] = dict(rows=records, heldout_px={
            mode: distribution([r['error_px'] for r in records if r['role']=='check' and r['mode']==mode])
            for mode in ('visible_segment', 'blur_extent')})
    dump(candidate.with_suffix('')/'near_ice_returns.json', result)
    return result


def turn_kinematics(reference, candidate, windows, pair_evidence):
    """Compare joint-local angular steps and the feet in a moving pelvis frame."""
    from .programme_world_player import dump

    old, new = ProgrammeMotion(reference), ProgrammeMotion(candidate)
    np.testing.assert_array_equal(old.packet['pts'], new.packet['pts'])
    digest = _sha256(pair_evidence)
    if str(new.packet['runner_pair_evidence_sha256']) != digest:
        raise ValueError('Different material motion evidence')
    with np.load(pair_evidence) as native:
        np.testing.assert_array_equal(native['pts'], new.packet['pts'])
        if str(native['source_sha256']) != str(new.packet['source_sha256']):
            raise ValueError('Material motion belongs to different footage')
    if any(str(old.packet[key]) != str(new.packet[key]) for key in ('camera_sha256', 'source_sha256')):
        raise ValueError('Turn comparison requires the same source and camera')
    report = dict(parameter_sha256=_sha256(candidate), reference_sha256=_sha256(reference),
                  source_sha256=str(new.packet['source_sha256']), reads_sha256=digest,
                  pair_evidence=str(pair_evidence), windows=[])
    for name, start, stop in windows:
        rows = np.flatnonzero((new.times >= start) & (new.times <= stop))
        if len(rows) < 2:
            raise ValueError('No complete source interval for turn ' + name)
        native_times = new.times[rows]
        times = np.linspace(native_times[0], native_times[-1], 4 * (len(rows) - 1) + 1)
        result = dict(action=name, source_s=[float(native_times[0]), float(native_times[-1])])
        for label, fn in [('before', old), ('after', new)]:
            q = fn.packet['local_quaternion'][rows][:, [12, 15]]
            q = q / np.linalg.norm(q, axis=2, keepdims=True)
            angles = np.degrees(2 * np.arccos(abs((q[:-1] * q[1:]).sum(2)).clip(0, 1)))
            peak_row, peak_joint = np.unravel_index(angles.argmax(), angles.shape)
            state = fn(times)
            gap = state['joints'][:, 7] - state['joints'][:, 8]
            relative = np.einsum('nji,nj->ni', state['rotations'][:, 0], gap)
            result[label] = dict(neck_and_head_peak_local_step_deg=float(angles.max()),
                                 peak_joint=('neck', 'head')[peak_joint],
                                 peak_arrival_s=float(native_times[peak_row+1]),
                                 peak_ankle_distance_m=float(np.linalg.norm(gap, axis=1).max()),
                                 relative_ankle_travel_m=float(np.linalg.norm(np.diff(relative, axis=0), axis=1).sum()))
        report['windows'].append(result)
    dump(candidate.with_suffix('') / 'turn_kinematics.json', report)
    return report


def action_checks(detail,materials,body_hash,source_hash):
    readings=json.loads(materials.read_text(encoding='utf8'))
    if readings['source_sha256']!=source_hash:raise ValueError('Wrong movement check source')
    rows=[]
    for row in readings['rows']:
        with np.load(detail/(row['shot']+'.npz')) as z:
            i=np.searchsorted(z['pts'],row['pts'])
            if i>=len(z['pts']) or z['pts'][i]!=row['pts'] or str(z['source_sha256'])!=source_hash:
                raise ValueError('Wrong native movement check exposure')
            boots=z['skate6_uv'][i,:,:3].mean(1)
            model=dict(left_boot=boots[0],right_boot=boots[1],left_wrist=z['joint55_uv'][i,20])
            for key,target in row['uv'].items():
                rows.append(dict(shot=row['shot'],pts=row['pts'],landmark=key,source_uv=target,
                                 error_px=float(np.linalg.norm(model[key]-target))))
    summary={key:distribution([r['error_px'] for r in rows if r['landmark']==key])
             for key in sorted({r['landmark'] for r in rows})}
    result=dict(parameter_sha256=body_hash,source_sha256=source_hash,reads_sha256=_sha256(materials),
                frames=len(readings['rows']),summary=summary,samples=rows)
    (detail/'action_source_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return summary


def audit(reg,out,path,materials,events_path):
    rec,pts,names,cam=calibration(reg)
    f=ProgrammeMotion(path)
    np.testing.assert_array_equal(f.packet['pts'],pts)
    if str(f.packet['camera_sha256'])!=rec['camera']['sha256'] or str(f.packet['source_sha256'])!=rec['source']['sha256']:
        raise ValueError('World motion/source binding mismatch')
    src=source_inputs(out,names,pts,reassociate=bool(f.packet.get('source_limb_association',False)))
    identified=load_subject_evidence(f.packet,out,pts,cam.shot_ids)
    if identified is not None:
        ids=identified['ids']
        for key in ('raw','whole','boxes'):
            src[key][ids]=identified[key]
        src['line_weight'][ids[identified['wrong_detector']]]=0
    folder=out/'full_world'/path.stem
    folder.mkdir(exist_ok=True,parents=True)
    scale=cam.info['metres_per_scene_unit']
    seconds=f.times;n=len(seconds)
    joint=[];gear=[];com=[];juv=[];suv=[]
    from .rebuild_exposure_body import moving_projection
    for i in range(0,n,128):
        ids=np.arange(i,min(n,i+128))
        y=f(seconds[ids])
        def nodes(s):
            return np.concatenate((s['joints'],s['skates'].reshape(len(ids),12,3)),axis=1)/scale
        tau=cam.readout_times(ids)
        opening=f(np.clip(seconds[ids]-.5*tau,seconds[0],seconds[-1]))
        closing=f(np.clip(seconds[ids]+.5*tau,seconds[0],seconds[-1]))
        uv=moving_projection(cam,np.stack((nodes(opening),nodes(y),nodes(closing)),1),ids)['uv']
        joint.extend(y['joints']);gear.extend(y['skates']);com.extend(y['com'])
        juv.extend(uv[:,:55]);suv.extend(uv[:,55:].reshape(-1,2,6,2))
    joint,gear,com,juv,suv=map(np.asarray,(joint,gear,com,juv,suv))
    # Identical native joints are used in both versions of this diagnostic;
    # RTMW landmark locations differ slightly from SMPL-X pivots.
    body_names=[16,17,18,19,20,21,1,2,4,5,7,8]
    def distance(pred,obs):
        ok=(obs[...,2]>.55)&np.isfinite(obs).all(-1)&(obs[...,0]>2)&(obs[...,0]<1918)&(obs[...,1]>2)&(obs[...,1]<1078)
        return np.where(ok,np.linalg.norm(pred-obs[...,:2],axis=-1),np.nan)
    body=distance(juv[:,body_names],src['whole'][:,5:17])
    foot=src['whole'][:,17:23].reshape(n,2,3,3)
    shoes=distance(suv[:,:,1:3],np.stack((foot[:,:,:2].mean(2),foot[:,:,2]),axis=2))
    blade=np.where(src['line_weight']>=1,segment_error(suv[:,:,3:],src['lines']),np.nan)
    meta=json.loads(Path(materials).read_text(encoding='utf8'))
    promoted={(s['pts'],s['foot']) for s in meta.get('reviewed_source',{}).get('promote_to_fit',[])}
    marked=[]
    independent=json.loads(Path(events_path).read_text(encoding='utf8')).get('held_out_steel',[])
    for obs in meta['samples']+meta.get('reviewed_source',{}).get('additional',[])+meta.get('full_fit',[])+independent:
        i=np.flatnonzero(pts==obs['pts'])[0];side=['left','right'].index(obs['foot'])
        error=segment_error(suv[i,side,3:],np.linspace(obs['segment'][0],obs['segment'][-1],5))
        marked.append(dict(pts=int(pts[i]),t=float(seconds[i]),foot=obs['foot'],px=round(float(error),2),
                           role='check' if obs.get('role')=='check' and (obs['pts'],obs['foot']) not in promoted else 'fit'))
    report=dict(parameter_sha256=_sha256(path),source_pts=[int(pts[0]),int(pts[-1])],projection='moving camera and articulated body at native sensor row time',
                frames=n,body_proxy_px=distribution(body),shoe_proxy_px=distribution(shoes),blade_candidate_px=distribution(blade),
                named_visible_steel=marked,shots={},cuts=[],flights=[])
    if identified is not None:
        report['identity_evidence_sha256']=str(f.packet['identity_evidence_sha256'])
        report['remeasured_subject_exposures']=len(identified['ids'])
        report['wrong_subject_blade_candidates_excluded']=int(identified['wrong_detector'].sum())
    mid=(seconds[1:]+seconds[:-1])*.5
    mixed=np.empty((2*n-1,2,3,3));mixed[::2]=gear[:,:,3:]
    for a in range(0,len(mid),128):
        b=min(len(mid),a+128)
        mixed[2*a+1:2*b+1:2]=f(mid[a:b])['skates'][:,:,3:]
    accel=np.linalg.norm(np.diff(mixed,n=2,axis=0)/.01**2,axis=-1)
    speed=np.linalg.norm(np.diff(f.packet['pelvis_world_m'],axis=0)/.02,axis=-1)
    report['world_root_speed_m_s']=distribution(speed)
    report['blade_half_frame_acceleration_m_s2']=[distribution(accel[:,foot]) for foot in range(2)]
    event_data=json.loads(Path(events_path).read_text(encoding='utf8'))
    from .programme_world_stability import glide
    # Keep the same eligible frame IDs to compare candidates whenever a reference is supplied.
    glide_weight,stations,_=glide(gear,joint[:,0],seconds,event_data)
    lateral=[];native_velocity=[]
    for a in range(0,n,128):
        ix=slice(a,min(a+128,n));state,vel,omega,shoe_v=f.velocities(seconds[ix])
        v=(shoe_v[:,:,3:,:2]*stations[ix,:,:,None]).sum(2)
        tangent=gear[ix,:,5,:2]-gear[ix,:,3,:2]
        tangent=tangent/np.linalg.norm(tangent,axis=2,keepdims=True).clip(.01)
        lateral.extend(abs(tangent[:,:,0]*v[:,:,1]-tangent[:,:,1]*v[:,:,0]))
        native_velocity.extend(shoe_v[:,:,4])
    lateral=np.asarray(lateral)
    report['steady_glide_lateral_speed_m_s']=[distribution(lateral[glide_weight[:,foot]>.45,foot]) for foot in (0,1)]
    report['independent_steel_px']=distribution([r['px'] for r in marked if r['role']=='check'])
    free_checks=[]
    for row in event_data.get('free_boot_pixels',{}).get('rows',[]):
        ft=['left','right'].index(row['foot']);i=int(np.searchsorted(pts,row['pts']))
        error=np.linalg.norm(suv[i,ft,:3].mean(0)-row['boot_centre_uv'])
        free_checks.append(dict(pts=int(pts[i]),time_s=float(seconds[i]),foot=row['foot'],role=row['role'],
                                error_px=round(float(error),2),reading_radius_px=row['radius_px']))
    report['free_boot_source_reads']=free_checks
    report['independent_free_boot_px']=distribution([v['error_px'] for v in free_checks if v['role']=='check'])
    from .programme_world_motion import quat_matrices
    knee=quat_matrices(f.packet['local_quaternion'][:,[4,5]])
    bend=np.degrees(np.arctan2(knee[:,:,2,1],knee[:,:,1,1]))
    off_axis=np.degrees(np.arccos(knee[:,:,0,0].clip(-1,1)))
    report['knee_model_angles_deg']=dict(min_flex=float(bend.min()),max_flex=float(bend.max()),
                    exposures_flex_below_minus_10=int((bend.min(1)<-10).sum()),
                    off_hinge_angle=distribution(off_axis),exposures_off_hinge_over_55=int((off_axis.max(1)>55).sum()))
    report['source_visibility']={
        'lower_body_crop':event_data.get('lower_body_crop',[]),
        'reported_raw_candidates':'Detector deviations include hidden limbs and incorrect physical identities. Named steel is scored separately.'}
    for name in names:
        ix=np.flatnonzero(cam.shot_ids==name);a,b=ix[0],ix[-1]+1
        write_packet(folder/(name+'.npz'),pts=pts[ix],joint55_uv=juv[ix],skate6_uv=suv[ix],
                     parameter_sha256=report['parameter_sha256'],source_sha256=rec['source']['sha256'],camera_sha256=rec['camera']['sha256'])
        metrics=dict(times=[seconds[a],seconds[b-1]],body=distribution(body[ix]),left=distribution(shoes[ix,0]),
                     right=distribution(shoes[ix,1]),blade=[distribution(blade[ix,k]) for k in range(2)])
        report['shots'][name]=metrics
        if a:
            t0=(seconds[a]+seconds[a-1])*.5
            s_before,v0,_,vs0=f.velocities([t0-1.e-6])
            s_after,v1,_,vs1=f.velocities([t0+1.e-6])
            report['cuts'].append(dict(t=float(seconds[a]),step_m=float(speed[a-1]*.02),speed_m_s=float(speed[a-1]),
                              blade_midpoint_velocity_difference_over_2us_m_s=float(np.linalg.norm(vs1-vs0,axis=-1).max())))
    for event in read_events(events_path,rec['source']['sha256']):
        event=registered_event(f,event)
        ix=(seconds>=event['takeoff'][1])&(seconds<=event['landing'][0]);t=seconds[ix]-seconds[ix][0];alpha=t/t[-1]
        measured=com[ix];linear=measured[:1]*(1-alpha[:,None])+measured[-1:]*alpha[:,None]
        linear[:,2]+=.5*9.80665*t*(t[-1]-t)
        report['flights'].append(dict(name=event['name'],max_ballistic_deviation_m=round(float(np.linalg.norm(linear-measured,axis=1).max()),4),
                fitted_com_accel_m_s2=np.round(2*np.polyfit(t,measured,2)[0],3).tolist(),
                maximum_lower_blade_height_m=round(float(gear[ix,:,3:,2].min(axis=(1,2)).max()),3),
                transition_fit=dynamics(f,event)))
    # Keep native errors to select source crops without replacing the source by these measurements.
    write_packet(folder/'errors.npz',pts=pts,body=body,shoes=shoes,blade=blade,root_speed_m_s=speed,
                 blade_acceleration_m_s2=accel,com=com,gear=gear,joints=joint,glide_weight=glide_weight,
                 lateral_speed_m_s=lateral,blade_centre_velocity_m_s=native_velocity)
    (folder/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(path,report['body_proxy_px'],report['shoe_proxy_px'],report['world_root_speed_m_s'],flush=True)
    return report
