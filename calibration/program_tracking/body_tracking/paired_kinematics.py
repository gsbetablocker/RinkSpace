"""Read-only A/B diagnostics for complete ProgrammeMotion checkpoints, on original time."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def quarter_clock(native):
    t = np.asarray(native, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Expected a strictly increasing native clock')
    return np.r_[(t[:-1, None] + np.diff(t)[:, None] * [0., .25, .5, .75]).ravel(), t[-1]]


def sagittal_bend(upper, lower, axis):
    """Directed thigh-to-shank angle about transported SMPL-X +X. Not a clinical angle."""
    axis = np.asarray(axis)
    a = upper - (upper*axis).sum(-1, keepdims=True)*axis
    b = lower - (lower*axis).sum(-1, keepdims=True)*axis
    angle = np.degrees(np.arctan2((np.cross(a, b)*axis).sum(-1), (a*b).sum(-1)))
    return np.where(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1) > 1.e-10, angle, np.nan)


def shot_slices(pts, scope):
    spans = {}; start = 0
    for shot in scope['shots']:
        s = shot['processing']; stop = start + s['native_frame_count']; name = shot['id']
        if (start >= stop or stop > len(pts) or pts[start] != s['first_pts'] or pts[stop-1] != s['last_pts']
                or name in spans or (stop < len(pts) and pts[stop] != s['stop_pts_exclusive'])):
            raise ValueError(f'Shot coverage mismatch: {name}')
        spans[name] = (start, stop); start = stop
    if start != len(pts) or list(spans) != scope['required_shot_ids'] or len(spans) != scope['required_shot_count']:
        raise ValueError('Programme shot coverage mismatch')
    return spans


def cut_steps(i, pts, t, paths):
    rows = []
    for a, role in zip(range(i-2, i+1), ['before', 'across', 'after']):
        if not 0 <= a < len(t)-1:
            rows.append({'role': role, 'missing': True}); continue
        dt = t[a+1]-t[a]; row: dict = dict(role=role, pts=pts[a:a+2].tolist(), source_s=t[a:a+2].tolist())
        for name, v in paths.items():
            d = v[a+1]-v[a]
            row[name] = dict(delta_m=d.tolist(), distance_m=float(np.linalg.norm(d)), speed_m_s=float(np.linalg.norm(d)/dt))
        rows.append(row)
    return rows


class Cavity:
    """Same-foot sidewalls and YZ outline of the lower foot or forward instep; cuff stays open."""
    def __init__(self, profile):
        from rinkspace.viewer3d.open_boot_topology import open_boot_shell
        faces, groups = open_boot_shell(profile)
        if not np.allclose(profile[:7, 1:], profile[7:, 1:], rtol=0, atol=1e-8):
            raise ValueError('Expected the ankle-local shoe extrusion along X')
        self.yz = profile[:7, 1:]; self.tongue_z = profile[4, 2]
        self.edge = np.roll(self.yz, -1, axis=0)-self.yz
        self.triangles = []
        for face in faces[groups['side_0_faces']]:
            yz = profile[face, 1:]
            self.triangles.append((yz[0], np.linalg.inv(yz[1:]-yz[0]), profile[face, 0], profile[face+7, 0]))

    def __call__(self, foot):
        yz = foot[..., 1:]; x = foot[..., 0]; enclosed = (yz[..., 0] < 0) | (yz[..., 1] > self.tongue_z)
        inside = np.zeros_like(enclosed); excess = np.zeros_like(x)
        for origin, inv, left, right in self.triangles:
            ab = (yz-origin) @ inv; w = np.concatenate([1-ab.sum(-1, keepdims=True), ab], axis=-1)
            mask = (w.min(-1) >= -1e-7) & enclosed
            side = np.maximum(w@left-x, x-w@right)
            excess = np.maximum(excess, np.where(mask, side, 0)); inside |= mask
        missing = enclosed & ~inside
        if missing.any():
            diff = yz[missing, None, :]-self.yz
            f = np.clip((diff*self.edge).sum(-1)/(self.edge*self.edge).sum(-1), 0, 1)
            excess[missing] = np.linalg.norm(diff-f[..., None]*self.edge, axis=-1).min(-1)
        return excess.max(axis=1)


class FootSurface:
    """Use only existing read-only model tensors; never call viewer preparation/cache APIs."""
    def __init__(self, packet, compact, model):
        from types import SimpleNamespace
        from rinkspace.viewer3d.prepare import FullSurface
        if compact.name != 'compact_smplx.npz':
            raise ValueError('Expected the unmodified player compact_smplx.npz')
        cat = SimpleNamespace(root=compact.parent, model_path=model, packet=dict(shared_betas=packet['betas'], body_scale=1.))
        self.surface = FullSurface(cat)
        np.testing.assert_allclose(self.surface.body.J, packet['rest'], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(self.surface.body.parents[1:], packet['parents'][1:])
        owner = self.surface.weights.argmax(1)
        self.ids = np.flatnonzero(np.isin(owner, [7, 8, 10, 11])); self.right = np.isin(owner[self.ids], [8, 11])
        self.cavities = [Cavity(side) for side in packet['boot_shell_local_m']]

    def measure(self, m, t, state):
        from .programme_world_motion import quat_matrices
        j, r = state['joints'], state['rotations']; root = r[:, 0]; rt = root.swapaxes(-1,-2)
        joints = (rt[:,None] @ (j[:,:22]-j[:,:1])[...,None])[...,0]
        frames = rt[:,None] @ r[:,:22]; hands = quat_matrices(m.rot(t)[:,25:]).reshape(-1,2,15,3,3)
        skin = self.surface.sample_vertices(joints, frames, self.ids, hand_local_R=hands, double_precision=True)
        return np.column_stack([c((frames[:,7+s,None].swapaxes(-1,-2) @
                                     (skin[:,self.right==s]-joints[:,7+s,None])[...,None])[...,0])
                                for s,c in enumerate(self.cavities)])


def sample_motion(m, times, foot=None):
    from .programme_world_player import equipment
    p = m.packet
    if 'skate_mesh_local_m' in p:
        raise ValueError('Detailed skate mesh supplied: the proxy-shell/rail analysis is not applicable')
    geo = equipment(p); parents = p['parents'][1:]; rest = p['rest']
    rest_lengths = np.linalg.norm(rest[1:]-rest[parents], axis=-1)
    chunks = {}
    for begin in range(0, len(times), 144):
        t = times[begin:begin+144]; state, v, w, gv = m.velocities(t)
        j, r, sk = state['joints'], state['rotations'], state['skates']
        ankle_z = r[:,[7,8],2]; h = j[:,[7,8],2,None]+np.einsum('nsi,ski->nsk', ankle_z, geo)
        signed = sagittal_bend(j[:,4:6]-j[:,1:3], j[:,7:9]-j[:,4:6], r[:,1:3,:,0])
        a, b = j[:,4:6]-j[:,1:3], j[:,7:9]-j[:,4:6]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1), (a*b).sum(-1)))
        ids = p['mass_ids']; arm = np.einsum('nsij,sj->nsi', r[:,ids], p['mass_offsets'])
        cv = np.einsum('nsi,s->ni', v[:,ids]+np.cross(w[:,ids],arm),p['mass_fraction'])
        values = dict(joints=j, com=state['com'], com_velocity=cv, com_acc=m.com_acceleration(t),
                      rail=sk[:,:,3:], rail_velocity=gv[:,:,3:], steel_z=h[:,:,14:].min(-1), boot_z=h[:,:,:14].min(-1),
                      knee_signed=signed, knee_bend=angle, pelvis_x=r[:,0,:,0],
                      relative_ankle_leg=(r[:,0].swapaxes(-1,-2) @ (j[:,7]-j[:,8])[...,None])[...,0],
                      local_leg_rate=np.degrees(np.linalg.norm(w[:,[1,2,4,5,7,8]]-w[:,[0,0,1,2,4,5]],axis=-1)),
                      bone_error=np.abs(np.linalg.norm(j[:,1:]-j[:,parents],axis=-1)-rest_lengths).max(1),
                      max_joint_speed=np.linalg.norm(v, axis=-1).max(1))
        if foot is not None:
            values['cavity'] = foot.measure(m, t, state)
        for key, val in values.items():
            if key != 'knee_signed' and not np.isfinite(val).all():
                raise ValueError(f'Nonfinite {key} near {t[0]}')
            if key not in chunks:
                chunks[key] = np.empty((len(times), *val.shape[1:]),dtype=float)
            chunks[key][begin:begin+len(t)] = val
    return chunks


def stats(x, t):
    x = np.asarray(x); t = np.asarray(t)
    good = np.isfinite(x); x, t = x[good], t[good]
    if not len(x):
        return {}
    p50, p95 = np.percentile(x, [50,95]); lo, hi = int(x.argmin()), int(x.argmax())
    return dict(min=float(x[lo]), min_s=float(t[lo]), p50=float(p50), p95=float(p95), max=float(x[hi]), max_s=float(t[hi]))


def paired_stats(x, y, t) -> dict:
    finite = np.isfinite(x) & np.isfinite(y); u, a, b = t[finite], x[finite], y[finite]
    return dict(eligible=len(t), pairs=len(u), a=stats(a,u), b=stats(b,u), b_minus_a=stats(b-a,u))


def norm(x):
    return np.linalg.norm(x,axis=-1)


def scalar_tracks(s):
    values = dict(com_z_m=s['com'][:,2], com_vxy_m_s=norm(s['com_velocity'][:,:2]),
                  com_vz_m_s=s['com_velocity'][:,2], com_az_m_s2=s['com_acc'][:,2],
                  bone_length_error_m=s['bone_error'], fastest_joint_m_s=s['max_joint_speed'],
                  ankle_separation_m=norm(s['relative_ankle_leg']), left_minus_right_ankle_pelvis_x_m=s['relative_ankle_leg'][:,0],
                  left_minus_right_ankle_pelvis_z_m=s['relative_ankle_leg'][:,2])
    for i, side in enumerate(('left','right')):
        m = {f'{side}_knee_sagittal_deg':s['knee_signed'][:,i], f'{side}_knee_bend_3d_deg':s['knee_bend'][:,i],
             f'{side}_rail_min_z_m':s['steel_z'][:,i], f'{side}_boot_min_z_m':s['boot_z'][:,i]}
        if 'cavity' in s:
            m[f'{side}_lower_foot_excess_m']=s['cavity'][:,i]
        for k,name in enumerate(('tail','middle','front')):
            m[f'{side}_{name}_speed_m_s'] = norm(s['rail_velocity'][:,i,k])
        for k,name in enumerate(('hip','knee','ankle')):
            m[f'{side}_{name}_local_speed_deg_s'] = s['local_leg_rate'][:,2*k+i]
        values.update(m)
    return values


def differences(a,b):
    def delta(key): return norm(b[key]-a[key])
    def per_frame(v): return v.reshape(len(v),-1).max(1)
    j = b['joints']-a['joints']
    values = dict(any_joint_m=per_frame(norm(j)), pelvis_m=norm(j[:,0]),
                  root_relative_any_joint_m=per_frame(norm(j-j[:,:1])), any_steel_node_m=per_frame(delta('rail')),
                  any_steel_node_velocity_m_s=per_frame(delta('rail_velocity')), com_m=delta('com'),
                  com_velocity_m_s=delta('com_velocity'), com_acceleration_m_s2=delta('com_acc'))
    for idx,name in [(4,'left_knee'),(5,'right_knee'),(7,'left_ankle'),(8,'right_ankle'),
                     (9,'chest'),(15,'head'),(20,'left_wrist'),(21,'right_wrist')]:
        values[name+'_m']=norm(j[:,idx])
    return values


def describe_window(t, ids, values, diff):
    return dict(samples=len(ids), native=int(np.count_nonzero(ids%4==0)),
                measures={k:paired_stats(v[ids],values[1][k][ids],t[ids]) for k,v in values[0].items()},
                paired_change={k:stats(d[ids],t[ids]) for k,d in diff.items()})


def native_paths(s):
    j = s['joints'][::4]; g = s['rail'][::4]
    return dict(com=s['com'][::4], pelvis=j[:,0], left_knee=j[:,4], right_knee=j[:,5],
                left_wrist=j[:,20],right_wrist=j[:,21],left_rail_mid=g[:,0,1],right_rail_mid=g[:,1,1])


def cut_velocity_kinks(steps):
    if any(s.get('missing') for s in steps):return {'missing_neighbour':True}
    dt=np.array([s['source_s'][1]-s['source_s'][0] for s in steps]); result={}
    for name in (k for k,v in steps[0].items() if isinstance(v,dict) and 'delta_m' in v):
        velocity=np.array([s[name]['delta_m'] for s in steps])/dt[:,None]
        turn=[]
        for a,b in zip(velocity[:-1],velocity[1:]):
            turn.append(float(np.degrees(np.arctan2(norm(np.cross(a,b)),a@b))) if min(norm(a),norm(b))>1e-9 else None)
        result[name]=dict(velocity_jump_m_s=norm(np.diff(velocity,axis=0)).tolist(),turn_deg=turn)
    return result


def event_windows(events, glides, actions):
    rows = []
    for key,group,label in [('rotations','rotation','name'),('spin_holds','supported_spin','form'),
                            ('hidden_free_skate','occlusion','side'),('lower_body_crop','cropped','both_boots_below_image')]:
        for row in events.get(key, []):
            rows.append((group, str(row[label]), row))
    for key,label in [('glides','declared_glide'),('unconstrained','no_fixed_stance')]:
        for row in glides.get(key,[]):
            rows.append((label,row.get('foot','unknown'),row))
    for row in actions.get('windows',[]): rows.append(('described_action',row['limb'],row))
    for row in events['flights']:
        rows.append(('source_transition_brackets',row['name'],dict(row,range=[row['takeoff'][0],row['landing'][1]])))
    return rows


def spin_measure(s,ids,foot):
    side = ('left','right').index(foot); g = s['rail'][ids]; support = g[:,side,1,:2]; free = g[:,1-side,1,:2]
    direction = g[:,side,2,:2]-g[:,side,0,:2]; horizontal = norm(direction)
    # Do not bridge a vertical rail: its projected yaw is undefined.
    turn = None if np.any(horizontal<1e-7) else float(np.diff(np.unwrap(np.arctan2(direction[:,1],direction[:,0]))).sum()/(2*np.pi))
    return dict(support_directed_turns_xy=turn, minimum_horizontal_chord_m=float(horizontal.min()),
                support_end_to_end_m=float(norm(support[-1]-support[0])),support_path_length_xy_m=float(norm(np.diff(support,axis=0)).sum()),
                free_orbit_radius_xy_p50_m=float(np.median(norm(free-support))))


def support_acceleration(m, lo, hi, interior):
    # At a C1 knot acceleration may jump. At either end inspect only the side inside the declared hold.
    knots=m.times[(m.times>lo)&(m.times<=hi)]
    times=np.unique(np.r_[lo,interior[(interior>=lo)&(interior<hi)],np.nextafter(knots,-np.inf),np.nextafter(hi,-np.inf)])
    az=np.concatenate([m.com_acceleration(times[i:i+192])[:,2] for i in range(0,len(times),192)]); k=az.argmin()
    u=times[k]; native=m.times[np.argmin(abs(m.times-u))]; from_left=(u<native and native-u<1e-10)
    return dict(n=len(times),min_m_s2=float(az[k]),worst_s=float(native if from_left else u),
                worst_side='left limit' if from_left else 'right limit' if native==u else 'interior sample',
                below_minus_g=int(np.sum(az < -9.80665)),meaning='sample count incl. one-sided limits, not number of film exposures')


def verify_source(scope, pts, time_base):
    import av
    from .action_clip_input import _sha256
    source = scope['source']; path = source['registered_path']
    if _sha256(path) != source['sha256']: raise ValueError('Source file digest mismatch')
    with av.open(str(path), mode='r') as movie:
        stream = movie.streams.video[0]; tb = stream.time_base
        if tb is None or [tb.numerator,tb.denominator] != list(time_base): raise ValueError('Original time base mismatch')
        span=scope['processing_scope']; first,last=span['first_pts'],span['last_pts']
        clock=np.array(sorted(pkt.pts for pkt in movie.demux(stream) if pkt.pts is not None and first<=pkt.pts<=last))
        np.testing.assert_array_equal(clock,pts)
        if span['native_frame_count'] != len(pts): raise ValueError('Original exposure count mismatch')
        return dict(path=str(path),sha256=source['sha256'],video_stream=stream.index,time_base=list(map(int,time_base)),
                    stream_start_pts=stream.start_time,container_start_us=movie.start_time, native_frames=len(pts),
                    pts=[int(pts[0]),int(pts[-1])], verification='Sorted demuxed original video presentation timestamps in declared processing range; no average FPS.')


def flight_measure(m,t):
    state=m(t); com=state['com']; z=com[:,2]; off,on=t[[0,-1]]; f=((t-off)/(on-off))[:,None]
    arc=com[0]+f*(com[-1]-com[0]); arc[:,2]+=.5*9.80665*(t-off)*(on-t)
    err=norm(arc-com); k=z.argmax()
    return dict(com_range_xy_m=float(norm(com[-1,:2]-com[0,:2])), sampled_apex_rise_m=float(z[k]-z[0]),
                sampled_apex_s=float(t[k]),ballistic_rms_m=float(np.sqrt(np.mean(err**2))),ballistic_max_m=float(err.max()),
                max_error_s=float(t[err.argmax()]), start_end_lowest_three_nodes_m=state['skates'][[0,-1],:,3:,2].min(-1).tolist())


def sparse_images(motions,cam,clock,scope,source,steel):
    from scipy.optimize import linear_sum_assignment
    from .programme_world_review import segment_error
    shots=cam.shot_ids; scale=cam.info['metres_per_scene_unit']; pts=sorted({r['pts'] for r in source['samples']+steel['rows']})
    indices=np.searchsorted(clock,pts)
    if np.any(indices>=len(clock)) or not np.array_equal(clock[indices],pts): raise ValueError('No exact PTS for image read')
    frames={pts[i]:i for i in range(len(pts))}; candidates=[]
    for m in motions:
        st=m(m.times[indices]); points=np.concatenate((st['joints'][:,[20,21]],st['skates'].reshape(-1,12,3)),axis=1)
        uv=cam.with_jacobian(points/scale,indices)[0]; candidates.append((uv[:,:2],uv[:,2:].reshape(-1,2,6,2)))
    records=[]; missing=[]
    for r in source['samples']:
        i=frames[r['pts']]; shot=r['shot']; stamp=r['pts']
        if shots[indices[i]]!=shot: raise ValueError('Image read assigned to wrong shot')
        for kind in ['boot_centres','wrists']:
            seen=np.asarray(r.get(kind,[])); named=r.get('feet') if kind=='boot_centres' else None
            if len(seen)<2: missing.append(dict(shot=shot,pts=stamp,kind=kind,missing=2-len(seen)))
            if not len(seen): continue
            estimates=[]
            for wrists,boots in candidates:
                predicted=boots[i,:,:3].mean(1) if kind=='boot_centres' else wrists[i]
                dist=norm(seen[:,None]-predicted)
                if named is None:
                    row,col=linear_sum_assignment(dist)
                else:
                    col=[('left','right').index(s) for s in named]; row=np.arange(len(seen))
                    if len(col)!=len(row) or len(set(col))!=len(col): raise ValueError('Invalid named shoe assignment')
                estimates.append(dist[row,col])
            for j,(a,b) in enumerate(zip(*estimates,strict=True)):
                records.append(dict(kind=kind,shot=shot,pts=stamp,side=named[j] if named is not None else 'unassigned',
                              role=r.get('role','historical_systematic_check'),source_uv=seen[j].tolist(),a_px=float(a),b_px=float(b)))
    for r in steel['rows']:
        i=frames[r['pts']]; side=r['side']; uv=np.asarray(r['visible_steel']); role=r['role']
        if side not in (0,1) or not len(uv): raise ValueError('Ambiguous jump steel reading')
        seg=np.vstack((uv,uv.mean(0))) if len(uv)==2 else uv
        a,b=[float(segment_error(boots[i,side,3:],seg)) for _,boots in candidates]
        records.append(dict(kind='jump_visible_segment',shot=str(shots[indices[i]]),pts=r['pts'],jump=r['jump'],phase=r['phase'],
                          side=('left','right')[side],role=role,source_uv=uv.tolist(),a_px=a,b_px=b))
    groups={}
    for kind,role in sorted({(r['kind'],r['role']) for r in records}):
        rows=[r for r in records if (r['kind'],r['role'])==(kind,role)]
        x,y,t=np.array([(r['a_px'],r['b_px'],motions[0].times[indices[frames[r['pts']]]]) for r in rows]).T
        groups[f'{kind}:{role}']=paired_stats(x,y,t)
    return dict(sampled_shots=sorted(set(r['shot'] for r in source['samples'])),systematic_exposures=len(source['samples']),
                programme_shots=scope['required_shot_count'],systematic_definition=source['definition'],steel_definition=steel['definition'],
                missing_systematic_slots=missing,role_groups_px=groups,rows=records,
                limit='Historical, already consulted development checks, not fresh blind ground truth. Anonymous assignment cannot test swaps. Steel averages point-to-polyline distances at visible endpoints and segment centre; never assumes a cropped edge is a whole blade.')


def compare(reference, candidate, spec):
    from .action_clip_input import _sha256
    from .programme_world_motion import ProgrammeMotion
    from .programme_world_fit import calibration
    from .programme_world_flight import registered_event, angular_variation
    inputs={k:Path(v).resolve() for k,v in spec.items()}; read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    identity={k:dict(path=str(v),sha256=_sha256(v)) for k,v in inputs.items()}
    docs={k:read(v) for k,v in inputs.items() if v.suffix.lower()=='.json'}
    scope=docs['scope']; events=docs['events']; mods=[ProgrammeMotion(p) for p in (reference,candidate)]
    p,bp=(m.packet for m in mods); pts=p['pts']; tb=p['time_base']; sha=str(p['source_sha256'])
    if not np.issubdtype(pts.dtype,np.integer) or not np.issubdtype(bp['pts'].dtype,np.integer):raise ValueError('Integer source PTS required')
    for key in ('source_sha256','time_base','pts','camera_sha256','parents'):
        np.testing.assert_array_equal(p[key],bp[key],err_msg=key)
    if sha!=scope['source']['sha256']: raise ValueError('Wrong scope source')
    np.testing.assert_array_equal(tb,[scope['source_clock'][k] for k in ('time_base_num','time_base_den')])
    for key in ('events','glides','actions','systematic','jump_reads'):
        doc=docs[key]
        if doc['source_sha256']!=sha: raise ValueError(f'{key} refers to another source')
        np.testing.assert_array_equal(tb,doc['time_base'])
    if events.get('programme',scope['programme_id'])!=scope['programme_id']:raise ValueError('Different programme')
    spans=shot_slices(pts,scope); clock=verify_source(scope,pts,tb); t=quarter_clock(mods[0].times)
    rec,stamps,names,cam=calibration(inputs['camera']);np.testing.assert_array_equal(stamps,pts)
    np.testing.assert_array_equal(names,list(spans))
    for name,(a,b) in spans.items():
        if not np.all(cam.shot_ids[a:b]==name):raise ValueError('Scope/camera shot boundary mismatch')
    if rec['source']['sha256']!=sha or rec['camera']['sha256']!=str(p['camera_sha256']):raise ValueError('Camera/source identity mismatch')
    report: dict=dict(schema='rinkspace.paired_kinematics.v1', motion_class='ProgrammeMotion', source=clock, inputs=identity,
                models=[dict(path=str(v.resolve()),sha256=_sha256(v)) for v in (reference,candidate)],
                camera_sha256=str(p['camera_sha256']),scene_values_sha256=cam.info['scene_values_sha256'],
                conditional_metres_per_scene_unit=cam.info['metres_per_scene_unit'], samples=len(t),
                between_samples=len(t)-len(pts), source_s=t[[0,-1]].tolist(),
                interpretation=['A=reference, B=candidate. Compare at identical source PTS and true quarter interval times, no temporal alignment or refit.',
                  'Every geometric/mass/speed quantity is model-derived in the shared conditionally metric rink. Frame-between values are interpolated, not extra evidence. Analytic velocities and accelerations are sampled, not certified continuous extrema; acceleration uses right limits at interior knots.',
                  'Signed sagittal knee angle uses transported thigh +X, +flexion, zero collinear. 3-D unsigned bend separately; rotation and twist are not clinical angle measurements. Pelvis-frame +X is left and +Z forward in the native rest convention.',
                  'Feet: 14-vertex open shell; full finite-width representative rendered rail, not detailed steel/teeth or measured ice. Heel/middle/front speeds are fixed material stations, not contact speeds. Foot test is lower/forward foot skin versus shell/sole, not cuff pressure or whole-body self-intersection.',
                  'Positive or negative height is not proof of real contact. Cropped, end-on, hidden and crossing motion is never labelled observed by this tool. Subject depth, actual mass and loads, real edge contact and unseen shoe anatomy remain unknown. No pass/fail acceptance threshold or filmed contact inferred.'],
                body_definition_changes={k:not np.array_equal(p.get(k),bp.get(k)) for k in ('rest','betas','mount_local_m','boot_shell_local_m','mass_ids','mass_offsets','mass_fraction','mass_inertia','relative_mass_per_skate')},
                appearance=events.get('footwear_appearance',{}).get('description'),near_board=events.get('footwear_appearance',{}).get('near_board',[]))
    if 'designation' in docs:
        des=docs['designation']; item=des['designation']; bound=_sha256(des['parameters'])
        if item['parameter_sha256']!=bound or des['sha256']!=bound or des['source']['sha256']!=sha:raise ValueError('Invalid designation binding')
        report['designation']=dict(version=item['version'],sha256=bound,matches=[v['sha256']==bound for v in report['models']])
    values=[]; states=[]; report['cavity_vertices']=[]
    if ('compact' in inputs)!=('model' in inputs):raise ValueError('Both compact and full skin tensors required')
    for m in mods:
        foot=None
        if 'compact' in inputs:
            if str(m.packet.get('boot_shaped_model_sha256',identity['model']['sha256']))!=identity['model']['sha256']:raise ValueError('Foot and full surface model digest differ')
            foot=FootSurface(m.packet,inputs['compact'],inputs['model']);report['cavity_vertices'].append([int((foot.right==s).sum()) for s in (0,1)])
        state=sample_motion(m,t,foot); states.append(state); values.append(scalar_tracks(state)); del foot
    d=differences(*states); all_ids=np.arange(len(t)); native=all_ids[::4]; between=all_ids[all_ids%4!=0]
    report['global']={k:describe_window(t,ii,values,d) for k,ii in [('native',native),('between',between)]}
    report['global']['union_counts']={name:{label:{clock_name:int(np.count_nonzero(mask[idx])) for clock_name,idx in [('native',native),('between',between)]}
             for label,mask in [(key,fn(state)) for key,state in zip(('a','b'),states)]} for name,fn in
             [('either_rail_below_zero',lambda s:s['steel_z'].min(1)<0),('either_boot_below_zero',lambda s:s['boot_z'].min(1)<0)]+
             ([('either_lower_foot_excess_over_5mm',lambda s:s['cavity'].max(1)>.005)] if 'cavity' in states[0] else [])}
    report['shots']={}; report['cuts']=[]; paths=[native_paths(s) for s in states]; previous=None
    for name,(a,b) in spans.items():
        report['shots'][name]=dict(pts=pts[[a,b-1]].tolist(),**describe_window(t,np.arange(4*a,4*(b-1)+1),values,d))
        if previous is not None:
            steps=[cut_steps(a,pts,t[::4],s) for s in paths]
            report['cuts'].append(dict(shots=[previous,name],pts=pts[a-1:a+1].tolist(),
                  a=steps[0],b=steps[1],world_velocity_kinks=[cut_velocity_kinks(x) for x in steps],
                  across_and_two_endpoints=describe_window(t,np.arange(4*(a-1),4*a+1),values,d)))
        previous=name
    report['windows']=[]; marked=np.zeros(len(t),bool)
    for kind,name,r in event_windows(events,docs['glides'],docs['actions']):
        lo,hi=r['range']; sel=(t>=lo-1.e-10)&(t<=hi+1.e-10); ids=np.flatnonzero(sel)
        if not len(ids) or lo<t[0]-1e-10 or hi>t[-1]+1e-10:raise ValueError(f'Window outside scope: {r}')
        marked|=sel; row:dict=dict(group=kind,name=name,source_annotation=r,**describe_window(t,ids,values,d))
        if kind=='supported_spin':
            row['support_motion']=[spin_measure(s,ids,r['support']) for s in states]
            row['com_z_acc_one_sided']=[support_acceleration(m,lo,hi,t[ids]) for m in mods]
        report['windows'].append(row)
    report['outside_declared_windows']=dict(role='Remainder includes transitions and unlabelled actions; NOT all proven ordinary glide',**describe_window(t,np.flatnonzero(~marked),values,d))
    report['flights']=[]; jump_names={r['name'] for r in events['rotations'] if r['kind']=='jump'}
    for e in events['flights']:
        left,right=[registered_event(m,e) for m in mods]; source_time=left.get('source_transition_s')
        lo,hi=source_time or [e['takeoff'][1],e['landing'][0]]
        q=np.r_[lo,t[(t>lo+1e-10)&(t<hi-1e-10)],hi]; row=dict(name=e['name'],scoring_jump=e['name'] in jump_names,
            source_annotation=e, baseline_brackets=[left['takeoff'],left['landing']], candidate_brackets=[right['takeoff'],right['landing']],
            evaluated_s=[lo,hi],role='baseline fitted transitions, fixed for both' if source_time else 'unambiguous bracket interior only; no exact transition assumed',
            candidate_reported_transition_s=right.get('source_transition_s'),sample_count=len(q),duration_s=hi-lo,
            metrics=[dict(**flight_measure(m,q), angular_momentum_relative_rms=angular_variation(m,q)['relative_vector_rms']) for m in mods])
        ids=np.flatnonzero((t>=lo)&(t<=hi));row['paired_change']={k:stats(x[ids],t[ids]) for k,x in d.items()};report['flights'].append(row)
    if jump_names!={r['name'] for r in report['flights'] if r['scoring_jump']}:raise ValueError('Missing scored flight')
    report['source_images']=sparse_images(mods,cam,pts,scope,docs['systematic'],docs['jump_reads'])
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('candidate',type=Path)
    parser.add_argument('--inputs',type=Path,required=True,help='JSON paths: scope, events, glides, actions, camera, systematic, jump_reads; optional compact+model and designation')
    args=parser.parse_args(argv); cfg=json.loads(args.inputs.read_text(encoding='utf-8-sig'))
    result=compare(args.reference,args.candidate,{k:args.inputs.resolve().parent/Path(v) for k,v in cfg.items()})
    # No output API that could overwrite parameters, registrations, or viewer caches.
    sys.stdout.write(json.dumps(result,ensure_ascii=True,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()
