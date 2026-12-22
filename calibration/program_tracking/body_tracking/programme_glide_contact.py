"""Resolve a filmed glide's blade heading using its endpoints and ice contact velocity."""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_ik import planted_leg, swing, unit
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices
from .programme_world_stability import glide


def heading_velocity_terms(rail, stations, ankle, ankle_velocity, contact_velocity):
    """Terms of the transverse material velocity after a yaw about the ankle."""
    axis = unit(rail[:, -1, :2]-rail[:, 0, :2])
    normal = np.stack((-axis[:, 1], axis[:, 0]), axis=1)
    along = (axis*ankle_velocity).sum(1)
    across = (normal*ankle_velocity).sum(1)
    internal = ((contact_velocity-ankle_velocity)*normal).sum(1)
    offset = ((rail[:, :, :2]-ankle[:, None, :2])*stations[:, :, None]).sum(1)
    return along, across, internal, (axis*offset).sum(1)


def filmed_support_translation(reg,out,path,observations,version,*,preserve_mass=False):
    """Fit skate yaw and in-plane translation during photographed single-edge glides."""
    from scipy.interpolate import BSpline, CubicHermiteSpline
    from .programme_pivot_motion import ease

    record,pts,_,camera=calibration(reg)
    motion=ProgrammeMotion(path)
    p=motion.packet
    doc=json.loads(observations.read_text(encoding='utf8'))
    if (doc['source_sha256']!=record['source']['sha256'] or doc['source_sha256']!=str(p['source_sha256'])
            or record['camera']['sha256']!=str(p['camera_sha256']) or _sha256(observations)!=str(p['glide_source_sha256'])):
        raise ValueError('The glide readings must match the recorded single-support fit')
    np.testing.assert_array_equal(pts,p['pts'])
    np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    seconds_per_tick=p['time_base'][0]/p['time_base'][1]
    scale=camera.info['metres_per_scene_unit']
    root=p['pelvis_world_m'].copy()
    quaternions=p['local_quaternion'].copy()
    occupied=np.zeros(len(pts),bool)
    reports=[]
    for shot,foot in sorted({(row['shot'],row['foot']) for row in doc['samples']}):
        sample=sorted((r for r in doc['samples'] if (r['shot'],r['foot'])==(shot,foot)),key=lambda r:r['pts'])
        side=('left','right').index(foot)
        breaks=np.flatnonzero(np.diff([r['pts'] for r in sample])*seconds_per_tick>.4)+1
        for group in np.split(np.arange(len(sample)),breaks):
            if len(group)<2:
                continue
            rows=[sample[k] for k in group]
            read_ids=np.searchsorted(pts,[r['pts'] for r in rows])
            np.testing.assert_array_equal(pts[read_ids],[r['pts'] for r in rows])
            a,b=motion.times[read_ids[[0,-1]]]
            ix=np.flatnonzero((motion.times>=a-.45)&(motion.times<=b+.45)&(camera.shot_ids==shot))
            if not np.all(camera.shot_ids[read_ids]==shot) or occupied[ix].any():
                raise ValueError('Each photographed glide requires a distinct support interval in its own shot')
            if not any(row['role']=='fit' for row in rows):
                continue
            occupied[ix]=True
            t=motion.times[ix]
            u=(t-t[0])/.06
            basis=BSpline.design_matrix(u,np.arange(-3,int(u[-1])+5),3).toarray()
            basis*=((ease((t-t[0])/.32)*ease((t[-1]-t)/.32))[:,None])
            between=np.sort(np.r_[t,(t[:-1]+t[1:])/2])
            curve=CubicHermiteSpline(t,basis,np.gradient(basis,t,axis=0,edge_order=2),axis=0)
            state,joint_v,_,velocity=motion.velocities(between)
            rail=state['skates'][:,side,3:]
            station=np.exp(-(rail[:,:,2]-rail[:,:,2].min(1,keepdims=True))/.016)
            station/=station.sum(1,keepdims=True)
            v=np.einsum('ij,ijk->ik',station,velocity[:,side,3:,:2])
            axis=unit(rail[:,-1,:2]-rail[:,0,:2])
            normal=np.column_stack((-axis[:,1],axis[:,0]))
            slip=(v*normal).sum(1)
            active=(between>=a-1e-8)&(between<=b+1e-8)
            keep=np.array([row['role']=='fit' for row in rows])
            fit=read_ids[keep]-ix[0]
            target=np.array([r['ends_uv'] for r in rows if r['role']=='fit'])
            with np.load(path.with_suffix('')/(shot+'.npz')) as store:
                ids=np.searchsorted(store['pts'],pts[read_ids[keep]])
                np.testing.assert_array_equal(store['pts'][ids],pts[read_ids[keep]])
                baseline=store['skate6_uv'][ids,side][:,[3,5]]
                if preserve_mass:
                    native=np.searchsorted(store['pts'],pts[ix])
                    np.testing.assert_array_equal(store['pts'][native],pts[ix])
                    photographed=store['skate6_uv'][native,side][:,[3,5]]
            reverse=np.linalg.norm(baseline-target[:,::-1],axis=(1,2))<np.linalg.norm(baseline-target,axis=(1,2))
            target[reverse]=target[reverse,::-1]
            if preserve_mass:
                inside=(t>=t[fit[0]])&(t<=t[fit[-1]])
                # The clock and lens move with the broadcast. Interpolate only
                # between nearby observed runner pairs in this one camera.
                rail_image=CubicSpline(t[fit],target)(t[inside]) if len(fit)>1 else target
                hip_offset=state['joints'][::2,7+side]-state['joints'][::2,1+side]
                rest=p['rest']
                reach=(np.linalg.norm(rest[4+side]-rest[1+side])
                       +np.linalg.norm(rest[7+side]-rest[4+side]))
            _,J=camera.with_jacobian(rail[::2][:,[0,2]]/scale,ix)
            _,body_J=camera.with_jacobian(state['joints'][::2, [0,15],:]/scale,ix)
            ankle=state['joints'][:,7+side]
            along,across,internal,lever=heading_velocity_terms(rail,station,ankle,joint_v[:,7+side,:2],v)
            offset_xy=rail[::2][:,[0,2],:2]-ankle[::2,None,:2]
            design,speed,accel=[curve(between,d) for d in range(3)]
            def geometry(c):
                control=c.reshape(-1,3)
                pose=design@control
                derivative=speed@control
                yaw=pose[:,2]
                cosine,sine=np.cos(yaw),np.sin(yaw)
                transverse=cosine*across-sine*along+internal+derivative[:,2]*lever
                transverse+=((cosine[:,None]*normal-sine[:,None]*axis)*derivative[:,:2]).sum(1)
                other=np.stack((-offset_xy[:,:,1],offset_xy[:,:,0]),axis=2)
                displacement=((cosine[::2,None,None]-1)*offset_xy+sine[::2,None,None]*other
                              +pose[::2,None,:2])
                screen=(J[:,:,:,:2]/scale@displacement[:,:,:,None])[...,0]
                return pose,derivative,transverse,screen
            def residual(c):
                pose,rate,transverse,screen=geometry(c)
                whole=(body_J[:,:,:,:2]/scale@pose[::2,None,:2,None])[...,0]
                film=[]
                if preserve_mass:
                    leg=hip_offset.copy()
                    leg[:,:2]+=pose[::2,:2]
                    limit=np.maximum(np.linalg.norm(hip_offset,axis=1),reach-.006)
                    film=np.r_[((photographed[inside]+screen[inside]-rail_image)/2.).ravel(),
                               np.maximum(0.,np.linalg.norm(leg,axis=1)-limit)/.0015]
                return np.r_[film,transverse[active]/(.090 if preserve_mass else .20),((baseline+screen[fit]-target)/1.6).ravel(),
                             (screen/5).ravel(),(whole/5.).ravel(),(pose/[.13,.13,.80]).ravel(),
                             (rate[~active]/[.7,.7,2.5]).ravel(),((accel@c.reshape(-1,3))/[25.,25.,85.]).ravel()]
            bounds=np.tile([.36,.36,1.12],basis.shape[1])
            options=dict(max_nfev=260,ftol=2e-5) if preserve_mass else dict(max_nfev=60)
            solution=least_squares(residual,np.zeros(len(bounds)),bounds=(-bounds,bounds),**options)
            if not solution.success:
                raise ValueError(solution.message)
            pose,_,revised,_=geometry(solution.x)
            shift=pose[::2,:2]
            turn=Rotation.from_rotvec(pose[::2,2,None]*[0.,0.,1.]).as_matrix()
            rotations=state['rotations'][::2]
            if preserve_mass:
                from .programme_held_pose import place_leg
                joints=state['joints'][::2];ankles=joints[:,[7,8]].copy()
                ankles[:,side,:2]+=shift
                attitudes=rotations[:,[7,8]].copy();attitudes[:,side]=turn@attitudes[:,side]
                initial=quat_matrices(quaternions[ix]);pelvis=root[ix].copy()
                for _ in range(9):
                    local=initial.copy()
                    for foot_index in (0,1):
                        place_leg(p,pelvis,local,foot_index,ankles[:,foot_index],attitudes[:,foot_index],joints[:,4+foot_index])
                    actual=evaluate_fk(pelvis,local,p,p['mount_local_m'])[3]
                    pelvis+=state['com'][::2]-actual
                saved=Rotation.from_matrix(local.reshape(-1,3,3)).as_quat().reshape(-1,55,4)
                quaternions[ix]=saved*np.where((saved*quaternions[ix]).sum(2)<0,-1,1)[:,:,None]
                root[ix]=pelvis
            else:
                root[ix,:2]+=shift
                boot=rotations[:,4+side].swapaxes(1,2)@turn@rotations[:,7+side]
                q=Rotation.from_matrix(boot).as_quat()
                quaternions[ix,7+side]=np.where((q*quaternions[ix,7+side]).sum(1,keepdims=True)<0,-q,q)
            reports.append(dict(shot=shot,foot=foot,source_s=[a,b],peak_before_after_m_s=[
                float(abs(slip[active]).max()),float(abs(revised[active]).max())],
                max_shift_m=float(np.linalg.norm(shift,axis=1).max()),max_yaw_deg=float(np.rad2deg(abs(pose[:,2])).max())))
    dest=path.with_name(version+'.npz')
    update=dict(p,pelvis_world_m=root,local_quaternion=quaternions,glide_translation_parent_sha256=_sha256(path))
    if preserve_mass:
        from .programme_mass_height import synchronize_native_root
        synchronize_native_root(update)
        update['pelvis_world_m'][~occupied]=p['pelvis_world_m'][~occupied]
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'filmed_edge_transverse_velocity',path=str(dest),parent=_sha256(path),sections=reports)
    return dest


def fit(reg, out, path, observations, version, *, previous_reads=None, endpoint_refit=False,
        continuous_stance=False):
    record, clock, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    packet = motion.packet
    source = json.loads(observations.read_text(encoding='utf8'))
    np.testing.assert_array_equal(clock, packet['pts'])
    np.testing.assert_array_equal(source['time_base'], packet['time_base'])
    if source['source_sha256'] != record['source']['sha256'] or str(packet['source_sha256']) != source['source_sha256']:
        raise ValueError('Glide observations and motion must use the same original')
    if str(packet['camera_sha256']) != record['camera']['sha256']:
        raise ValueError('Glide motion uses a different camera')
    readings=source['samples']
    if previous_reads is not None:
        previous=json.loads(previous_reads.read_text(encoding='utf8'))
        if (source['previous_sha256']!=_sha256(previous_reads) or str(packet['glide_source_sha256'])!=_sha256(previous_reads)
                or readings[:len(previous['samples'])]!=previous['samples']):
            raise ValueError('The glide extension changed its earlier source observations')
        readings=readings[len(previous['samples']):]
    scale = camera.info['metres_per_scene_unit']
    result = quat_matrices(packet['local_quaternion'])
    root = packet['pelvis_world_m'].copy()
    times = motion.times
    occupied = np.zeros((len(clock), 2), bool)
    reports = []
    for (shot, foot) in sorted({(r['shot'], r['foot']) for r in readings}):
        side = ('left', 'right').index(foot)
        samples = sorted((r for r in readings if r['shot'] == shot and r['foot'] == foot),
                         key=lambda r: r['pts'])
        ids = np.searchsorted(clock, [r['pts'] for r in samples])
        np.testing.assert_array_equal(clock[ids], [r['pts'] for r in samples])
        for group in np.split(np.arange(len(ids)), np.where(np.diff(times[ids]) > .4)[0]+1):
            a, b = times[ids[group[[0, -1]]]]
            if b <= a:
                continue
            # The pictured support is identified in this shot. Taper its
            # correction on both sides while retaining the existing world
            # trajectory and its continuous interpolation through a cut.
            rows = np.flatnonzero((times >= a-.30) & (times <= b+.30) & (camera.shot_ids == shot))
            if occupied[rows].any():
                raise ValueError('Overlapping support windows need a coupled two-skate fit')
            occupied[rows, side] = True
            t = times[rows]
            guard = np.clip(np.minimum((t-t[0])/max(.02, a-t[0]), (t[-1]-t)/max(.02, t[-1]-b)), 0, 1)
            guard = guard**3*(10-15*guard+6*guard**2)
            state, _, _, material_velocity = motion.velocities(t)
            joints, rotations = state['joints'], state['rotations']
            rail = state['skates'][:, side, 3:]
            relative_height = rail[:, :, 2]-rail[:, :, 2].min(1, keepdims=True)
            station = np.exp(-relative_height/.016)
            station /= station.sum(1, keepdims=True)
            contact = (station[:, :, None]*rail).sum(1)
            velocity = (station[:, :, None]*material_velocity[:, side, 3:]).sum(1)
            pivot = contact[:, None]
            native_uv = camera.project(rail/scale, rows)
            with np.load(path.with_suffix('')/(shot+'.npz')) as frames:
                np.testing.assert_equal(str(frames['source_sha256']), source['source_sha256'])
                indices = np.searchsorted(frames['pts'],clock[rows])
                np.testing.assert_array_equal(frames['pts'][indices],clock[rows])
                baseline = frames['skate6_uv'][indices,side,3:]
            row_time_offset = baseline-native_uv
            use = [k for k in group if samples[k]['role'] == 'fit']
            fi = ids[use]-rows[0]
            ends = np.array([samples[k]['ends_uv'] for k in use])
            previous = baseline[fi][:, [0, 2]]
            reverse = np.linalg.norm(ends-previous[:, ::-1], axis=(1, 2)) < np.linalg.norm(ends-previous, axis=(1, 2))
            ends[reverse] = ends[reverse, ::-1]
            radius = np.array([samples[k]['radius_px'] for k in use])
            drag=next((entry for entry in source.get('drag_contacts',[])
                       if entry['shot']==shot and entry['foot']==('left','right')[1-side]
                       and entry['range'][0]<=b and entry['range'][1]>=a),None)
            # A sustained two-foot slide can turn within the measured interval.
            # The temporal basis uses native time and never reads check labels.
            count = max(3, 1+round((b-a)/.07)) if continuous_stance and drag else 3
            knots = np.linspace(a, b, count)
            design = CubicSpline(knots, np.eye(count), bc_type='clamped')(t.clip(a, b))*guard[:, None]
            active = (t >= a-1e-7) & (t <= b+1e-7)
            contact_height = np.interp(t, t[active], rail[active, :, 2].min(1))
            def geometry(x):
                yaw, dx, dy = (design@x.reshape(count, 3)).T
                rotation = Rotation.from_rotvec(yaw[:, None]*[0., 0., 1.]).as_matrix()
                shift = np.stack((dx, dy, -guard*contact_height), axis=1)
                blade = np.einsum('nij,nkj->nki', rotation, rail-pivot)+pivot+shift[:, None]
                return yaw, rotation, shift, blade
            def errors(x):
                yaw, _, shift, blade = geometry(x)
                uv = camera.project(blade/scale, rows)+row_time_offset
                normal = blade[:, 2, :2]-blade[:, 0, :2]
                normal = np.stack((-normal[:, 1], normal[:, 0]), axis=1)/np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), .01)
                hvel = velocity[:, :2]+np.gradient(shift[:, :2], t, axis=0)
                slip = (normal*hvel).sum(1)
                fit_weight=3. if endpoint_refit else 1.
                chord_prior = []
                if continuous_stance and drag:
                    observed_chords = ends[:,1]-ends[:,0]
                    chord = uv[active,2]-uv[active,0]
                    expected = np.column_stack([np.interp(t[active],t[fi],coord)
                                                for coord in observed_chords.T])
                    chord_prior = ((chord-expected)/6.).ravel()
                return np.r_[(fit_weight*(uv[fi][:, [0, 2]]-ends)/radius[:, None, None]).ravel(),
                             chord_prior,
                             (slip[active]/.38).ravel(),
                             ((uv[active].mean(1)-baseline[active].mean(1))/13).ravel(),
                             (shift[active]/.09).ravel(), (yaw[active]/1.5).ravel(),
                             np.diff(yaw, n=2)/.032, (np.diff(shift, n=2, axis=0)/.002).ravel()]
            reach=.16 if endpoint_refit else .10
            limit = np.tile([1.34,reach,reach], count)
            optimum = least_squares(errors, np.zeros(len(limit)), bounds=(-limit, limit), max_nfev=90)
            if not optimum.success:
                raise ValueError(optimum.message)
            yaw, turn, shift, blade = geometry(optimum.x)
            hip, knee, ankle = 1+side, 4+side, 7+side
            offset = joints[:, ankle]-contact
            ankle_shift = shift+(turn@offset[..., None]).squeeze(-1)-offset
            posed = result[rows].copy()
            thigh, hinge, _ = planted_leg(posed, rotations, joints, packet['rest'], side, -ankle_shift)
            if continuous_stance:
                # At near-full leg extension the exact two-link inverse has
                # singular angular velocity. Share the remaining translation
                # with the pelvis while preserving the measured blade target.
                relative = posed[:,knee].swapaxes(-1,-2)@hinge
                delta = Rotation.from_matrix(relative).as_rotvec()[:,0]
                bend = .20*np.tanh(delta/.20)
                hinge = posed[:,knee]@Rotation.from_rotvec(bend[:,None]*[1.,0.,0.]).as_matrix()
                rest=packet['rest']
                direct = rotations[:,hip]@(rest[knee]-rest[hip]+hinge@(rest[ankle]-rest[knee]))[...,None]
                target = joints[:,ankle]-joints[:,hip]+ankle_shift
                thigh = rotations[:,0].swapaxes(-1,-2)@swing(direct[:,:,0],target)@rotations[:,hip]
            upper = rotations[:, 0]@thigh
            shank = upper@hinge
            rest = packet['rest']
            knee_offset = upper@(rest[knee]-rest[hip])
            tibia = shank@(rest[ankle]-rest[knee])
            thigh_axis = unit(-knee_offset-tibia)
            boot_orientation = turn@rotations[:, ankle]
            knee_baseline = camera.project(joints[:, knee:knee+1]/scale, rows)[:, 0]
            # A change in blade heading is shared through the hip and the
            # flexed knee. Penalize knee image drift and large changes to the
            # boot-to-shank rotation while keeping the ankle and rail fixed.
            def distribute(x):
                swivel, twist = (design@x.reshape(count, 2)).T
                swing = Rotation.from_rotvec(thigh_axis*swivel[:, None]).as_matrix()
                lower_axis = unit(-(swing@tibia[..., None]).squeeze(-1))
                tibia_turn = Rotation.from_rotvec(lower_axis*twist[:, None]).as_matrix()
                femur = swing@upper
                lower = tibia_turn@swing@shank
                return femur, lower, lower.swapaxes(-1,-2)@boot_orientation, swivel, twist
            def joint_errors(x):
                femur, _, boot, swivel, twist = distribute(x)
                kneecap = joints[:, hip]+femur@(rest[knee]-rest[hip])
                pixel = camera.project(kneecap[:, None]/scale, rows)[:,0]-knee_baseline
                rotation_error = Rotation.from_matrix(posed[:, ankle].swapaxes(-1,-2)@boot).as_rotvec()
                knee_angle = np.arccos(np.clip((unit(tibia)*unit(knee_offset)).sum(1), -1, 1))
                return np.r_[(pixel/7.).ravel(), (rotation_error/.18).ravel(), swivel/.9,
                             twist/(.055+.13*np.sin(knee_angle))]
            limits = np.tile([1.55, .32], count)
            distribution = least_squares(joint_errors, np.zeros(len(limits)), bounds=(-limits,limits))
            femur, lower, boot, _, _ = distribute(distribution.x)
            posed[:, hip], posed[:, knee] = rotations[:,0].swapaxes(-1,-2)@femur, femur.swapaxes(-1,-2)@lower
            posed[:, ankle] = boot
            _, _, actual, _ = evaluate_fk(root[rows], posed, packet, packet['mount_local_m'])
            # A near-straight leg may not reach its target. Carry only the
            # unreachable remainder in the pelvis, keeping the other blade
            # with its original ankle pose.
            body_shift = blade.mean(1)-actual[:, side, 3:].mean(1)
            other = 1-side
            drag_shift=np.zeros_like(body_shift)
            if drag is not None:
                from .programme_world_player import equipment
                hardware=equipment(packet)[other,:14]
                shell=joints[:,7+other,None]+np.einsum('tij,vj->tvi',rotations[:,7+other],hardware)
                low=np.minimum(shell[:,:,2].min(1),state['skates'][:,other,3:,2].min(1))
                on=(t>=drag['range'][0]-1e-7)&(t<=drag['range'][1]+1e-7)
                drag_shift[:,2]=-guard*np.interp(t,t[on],low[on])
            for bone, R in zip((1+other,4+other,7+other),
                               planted_leg(posed,rotations,joints,rest,other,body_shift-drag_shift),strict=True):
                posed[:,bone] = R
            root[rows] += body_shift
            if drag is not None:
                current_j,current_r,current_g,_=evaluate_fk(root[rows],posed,packet,packet['mount_local_m'])
                shell=current_j[:,7+other,None]+np.einsum('tij,vj->tvi',current_r[:,7+other],hardware)
                missed=np.minimum(shell[:,:,2].min(1),current_g[:,other,3:,2].min(1))-(low+drag_shift[:,2])
                extra=np.zeros_like(body_shift);extra[:,2]=-np.maximum(0.,missed)
                for bone,R in zip((hip,knee,ankle),planted_leg(posed,current_r,current_j,rest,side,extra),strict=True):
                    posed[:,bone]=R
                root[rows]+=extra
            result[rows] = posed
            reports.append(dict(shot=shot, foot=foot, source_s=[float(a),float(b)],
                                maximum_turn_deg=float(np.rad2deg(abs(yaw)).max()),
                                maximum_contact_shift_m=float(np.linalg.norm(shift,axis=1).max())))
    dest = path.with_name(version+'.npz')
    write_packet(dest, **dict(packet, pelvis_world_m=root, local_quaternion=make_quat(result),
                 glide_parent_sha256=_sha256(path), glide_source_sha256=_sha256(observations)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'), **dict(phase))
    log(out, 'source_glide_headings', parameter_sha256=_sha256(dest), sections=reports)
    return dest


def filmed_glides(reg, out, path, landmarks, event_file, local_glides, version):
    """Fit continuous ankle headings in long glides where a shoe is visible.

    A candidate must still project onto the original heel, toe and shoe. The
    reduced horizontal velocity cost applies only to a likely supporting edge.
    The skate rotates about the vertical through its ankle, preserving the
    height of every skate material point at each native exposure.
    """
    from scipy.ndimage import gaussian_filter1d
    record, pts, shot_names, cam = calibration(reg)
    motion = ProgrammeMotion(path)
    packet = motion.packet
    source = record['source']['sha256']
    events = json.loads(event_file.read_text(encoding='utf8'))
    anchors = json.loads(local_glides.read_text(encoding='utf8'))
    np.testing.assert_array_equal(pts, packet['pts'])
    if (events['source_sha256'] != source or anchors['source_sha256'] != source or
            str(packet['source_sha256']) != source or str(packet['camera_sha256']) != record['camera']['sha256']):
        raise ValueError('Skating headings require the bound source and camera')
    with np.load(landmarks) as z:
        np.testing.assert_array_equal(pts, z['pts'])
        if str(z['source_sha256']) != source:
            raise ValueError('Shoe observations belong to another film')
        body = z['whole']
    t = motion.times
    state = motion(t)
    gear, joints, rotations = (state[k] for k in ('skates', 'joints', 'rotations'))
    weight, stations, _ = glide(gear, joints[:,0], t, events)
    excluded = np.zeros(len(t), bool)
    for event in events['flights']:
        excluded |= (t >= event['takeoff'][0]-.35) & (t <= event['landing'][1]+.35)
    for event in events.get('rotations', []):
        a,b = event['range']
        excluded |= (t>=a-.30) & (t<=b+.30)
    for point in anchors['samples']:
        excluded |= abs(pts-point['pts']) < .45*packet['time_base'][1]/packet['time_base'][0]
    velocity, ankle_velocity = [], []
    for i in range(0,len(t),192):
        _, joint_velocity, _, blade_velocity = motion.velocities(t[i:i+192])
        velocity.extend(blade_velocity)
        ankle_velocity.extend(joint_velocity[:,[7,8],:2])
    velocity, ankle_velocity = np.asarray(velocity), np.asarray(ankle_velocity)
    contact_v = (velocity[:, :, 3:, :2]*stations[:, :, :, None]).sum(2)
    base_uv = []
    for name in shot_names:
        with np.load(path.with_suffix('')/(name+'.npz')) as z:
            np.testing.assert_array_equal(z['pts'], pts[cam.shot_ids==name])
            base_uv.extend(z['skate6_uv'])
    base_uv = np.asarray(base_uv)
    rows = np.arange(len(t))
    scale = cam.info['metres_per_scene_unit']
    result = quat_matrices(packet['local_quaternion'])
    reports = []
    for s in (0,1):
        hip,knee,ankle = 1+s,4+s,7+s
        toe = body[:,17+3*s:19+3*s,:]
        heel = body[:,19+3*s,:]
        target = np.stack((toe[:,:,:2].mean(1),heel[:,:2]),axis=1)
        confidence = np.minimum(heel[:,2],toe[:,:,2].min(1))
        observed = np.isfinite(target).all((1,2)) & (confidence>.62)
        target = np.nan_to_num(target)
        confidence *= np.exp(-.5*(np.linalg.norm(target-base_uv[:,s,1:3],axis=2).max(1)/28.)**2)
        confidence = np.where(observed,confidence,0.)
        visible = ((base_uv[:,s]>[3,3]) & (base_uv[:,s]<[1916,1076])).all((1,2))
        floor = gear[:,:,3:,2].min(2)
        support = weight[:,s]*np.clip((.046-floor[:,s])/.029,0,1)
        support *= np.clip((floor[:,1-s]-floor[:,s]-.012)/.053,0,1)
        support *= np.clip((confidence-.18)/.52,0,1)*visible*~excluded
        allowed = support>.18
        original = gear[:,s]
        origin = joints[:,ankle,None]
        along, across, internal, lever = heading_velocity_terms(
            original[:,3:], stations[:,s], joints[:,ankle], ankle_velocity[:,s], contact_v[:,s])
        optical = cam.project(original/scale,rows)
        optical_offset = base_uv[:,s]-optical
        angle = np.radians(np.arange(-48,49,4))
        nsteps = len(angle)
        cost = np.empty((len(t),nsteps))
        for k,beta in enumerate(angle):
            turn = Rotation.from_rotvec([0,0,beta]).as_matrix()
            shoe = origin+(original-origin)@turn.T
            uv = cam.project(shoe/scale,rows)+optical_offset
            difference = uv[:,1:3]-target
            # Confidence falls when the photographed shoe cannot be
            # associated. An invisible skate never receives a heading.
            film = np.minimum(30,np.linalg.norm(difference,axis=2))
            drift = np.linalg.norm(uv-base_uv[:,s],axis=2)
            cost[:,k] = (confidence*np.mean((film/7.)**2,axis=1) + (drift.mean(1)/6.)**2
                         + (drift.max(1)/12.)**2 + (beta/.62)**2)
            if beta:
                cost[~allowed,k] = 1e6
        # Penalize rapid alternating yaw signs. Backtracking recovers the
        # whole source-clock sequence, including any backward skating.
        transition = ((angle[:,None]-angle[None,:])/.060)**2
        delta = angle[None,:]-angle[:,None]
        midpoint = (angle[None,:]+angle[:,None])*.5
        cosine, sine = np.cos(midpoint), np.sin(midpoint)
        parents = np.zeros(cost.shape,dtype=np.int16)
        last = cost[0].copy()
        for i in range(1,len(t)):
            # Material velocity relative to the ankle rotates with the
            # blade. The yaw rate also moves the contact point about it.
            slip = (cosine*(across[i-1]+across[i])*.5-sine*(along[i-1]+along[i])*.5
                    + (internal[i-1]+internal[i])*.5
                    + delta/(t[i]-t[i-1])*(lever[i-1]+lever[i])*.5)
            options = last[:,None]+transition+min(support[i-1],support[i])*(slip/.55)**2
            parents[i] = options.argmin(0)
            last = cost[i]+options.min(0)
            last -= last.min()
        idx = np.empty(len(t),int)
        idx[-1] = last.argmin()
        for i in range(len(t)-1,0,-1):
            idx[i-1] = parents[i,idx[i]]
        beta = gaussian_filter1d(angle[idx],2.,mode='nearest')
        beta[excluded] = 0
        turn = Rotation.from_rotvec(beta[:,None]*[0.,0.,1.]).as_matrix()
        # A modest amount of tibial twist can accompany a flexed knee.
        # It does not change the positions of the hip, knee or ankle.
        axis = unit(joints[:,knee]-joints[:,ankle])
        tibia_turn = Rotation.from_rotvec(axis*(.19*beta*axis[:,2])[:,None]).as_matrix()
        shank = tibia_turn@rotations[:,knee]
        result[:,knee] = rotations[:,hip].swapaxes(-1,-2)@shank
        result[:,ankle] = shank.swapaxes(-1,-2)@turn@rotations[:,ankle]
        reports.append(dict(foot=('left','right')[s],observed_frames=int(allowed.sum()),
                            adjusted_over_five_deg=int((abs(beta)>np.radians(5)).sum()),
                            maximum_yaw_deg=float(np.rad2deg(abs(beta)).max())))
    dest = path.with_name(version+'.npz')
    write_packet(dest,**dict(packet,local_quaternion=make_quat(result),glide_track_sha256=_sha256(landmarks),
                             glide_track_parent_sha256=_sha256(path)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'visible_glide_headings',parameter_sha256=_sha256(dest),feet=reports)
    return dest


def glide_samples(motion, times, template=None, *, batch=2048):
    """Analytic material velocities and applicabilities on a motion curve.

    For an edge roll, do not differentiate the location of the tangency
    on the runner. The steel's velocity is the ankle velocity plus omega
    cross the lever arm to the instantaneous contact material point.
    Keeping shell clearance separate also identifies boot/knee slides.
    """
    from .skate_template import SkateParameters, build_skate, edge_tangent
    p = motion.packet
    if template is None:
        geom = json.loads(str(p['assembly_registration_json']))
        template = build_skate(SkateParameters.from_registration(geom))
    times = np.atleast_1d(np.asarray(times, float))
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or batch <= 0:
        raise ValueError('A non-empty one-dimensional source clock is required')
    chunks = []
    for start in range(0, len(times), batch):
        ts = times[start:start+batch]
        value, v, omega, _ = motion.velocities(ts)
        ankle = value['joints'][:, 7:9]
        rot = value['rotations'][:, 7:9]
        B = rot @ p['shoe_mount_basis']
        cp, fwd, pick = edge_tangent(template, B)
        arm = (B @ (cp-p['shoe_anchor_local_m'])[..., None])[..., 0]
        pos = ankle + arm
        speed = v[:, 7:9] + np.cross(omega[:, 7:9], arm)
        floor = ankle[..., 2] + (p['skate_mesh_local_m'] @ rot[..., 2, :, None]).min(axis=-2)[..., 0]
        chunks.append(dict(
            time_s=ts, shoe_contact_m=cp, world_contact_m=pos, solid_floor_m=floor,
            tangent=fwd, pick=pick, normal_m_s=speed[..., 2],
            transverse_m_s=fwd[..., 0]*speed[..., 1]-fwd[..., 1]*speed[..., 0],
            along_m_s=(speed[..., :2]*fwd).sum(-1),
            tilt_rad=np.arctan2(-B[..., 2, 0], B[..., 2, 2]),
            bank_rad=np.arctan2(B[..., 2, 1], B[..., 2, 2])))
    return {k:np.concatenate([row[k] for row in chunks]) for k in chunks[0]}

