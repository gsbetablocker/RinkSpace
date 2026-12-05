"""Constrain the skater-plus-skates COM between photographed blade contacts."""
import json

import numpy as np
from scipy.linalg import lstsq

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_motion import ProgrammeMotion


def fit(reg, out, path, reads, version):
    record, pts, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    packet = motion.packet
    doc = json.loads(reads.read_text(encoding='utf8'))
    audit = json.loads((path.with_suffix('') / 'audit.json').read_text(encoding='utf8'))
    if (doc['source_sha256'] != record['source']['sha256'] or doc['source_sha256'] != str(packet['source_sha256'])
            or str(packet['camera_sha256']) != record['camera']['sha256'] or audit['parameter_sha256'] != _sha256(path)):
        raise ValueError('Flight readings and audited motion must belong to the same camera and film')
    np.testing.assert_array_equal(pts, packet['pts'])
    np.testing.assert_array_equal(doc['time_base'], packet['time_base'])
    audits = {row['name']: row['transition_fit'] for row in audit['flights']}
    delta_root = np.zeros_like(packet['pelvis_world_m'])
    records = []
    for event in doc['flights']:
        # The blades are blurred at release. Use the previous transition timing
        # within the source bracket, keeping a margin of half an exposure.
        edges = audits[event['name']]
        off, on = [np.clip(edges[key]['estimated_source_s'], lo + .01, hi - .01)
                   for key, (lo, hi) in zip(('takeoff', 'landing'), (event['off'], event['on']))]
        ix = np.flatnonzero((motion.times >= off - .64) & (motion.times <= on + .64))
        if not np.all(camera.shot_ids[ix] == event['shot']):
            raise ValueError('Flight smoothing window crosses a camera cut')
        t = motion.times[ix]
        n = len(t)
        dt = np.median(np.diff(t))
        air = (t >= off - .5 * dt) & (t <= on + .5 * dt)
        state = motion(t)
        com = state['com']
        points = np.concatenate((state['joints'][:, [0, 4, 5, 15, 20, 21]],
                                 state['skates'][:, :, 3:].reshape(n, 6, 3)), 1)
        scale = camera.info['metres_per_scene_unit']
        uv, jac = camera.with_jacobian(points / scale, ix)
        jac /= scale
        size = n * 3 + 6
        blocks, targets = [], []
        def add(matrix, target):
            blocks.append(matrix.reshape(-1, size))
            targets.append(np.asarray(target).ravel())
        def block(values):
            width = values.shape[1]
            result = np.zeros((n, width, size))
            for i in range(n):
                result[i, :, 3*i:3*i+3] = values[i]
            return result
        identity = np.broadcast_to(np.eye(3), (n, 3, 3))
        each = block(identity)
        # Use RMS projection over actual body and steel, leaving ray depth
        # less constrained. Smooth the *correction* through both transitions.
        image = block(jac.reshape(n, -1, 3)) / (4.5 * np.sqrt(points.shape[1]))
        add(image, np.zeros(image.shape[:2]))
        add(each / .45, np.zeros((n, 3)))
        add(np.diff(each, axis=0) / (dt * 1.15), np.zeros((n-1, 3)))
        add(np.diff(each, n=2, axis=0) / (dt**2 * 11.), np.zeros((n-2, 3)))
        add(each[[0, 1, -2, -1]] / .00015, np.zeros((4, 3)))
        x = t - (off + on) / 2
        gravity = np.c_[0*x, 0*x, -.5 * 9.80665 * x**2]
        ballistic = each[air].copy()
        ballistic[:, :, -6:-3] = -np.eye(3)
        ballistic[:, :, -3:] = -x[air, None, None] * np.eye(3)
        add(ballistic / .00135, (gravity[air] - com[air]) / .00135)
        bottom = state['skates'][:, :, 3:, 2].min(2)
        foot = ('left', 'right').index(event['landing'])
        for weights, level in ((ease((t - off + .14)/.06)*ease((off + .012 - t)/.028), bottom.min(1)),
                               (ease((t - on + .012)/.028)*ease((on + .16 - t)/.07), bottom[:, foot])):
            use = weights > 0
            w = weights[use] / .012
            add(each[use, 2] * w[:, None], -level[use] * w)
        design = np.concatenate(blocks)
        target = np.concatenate(targets)
        solution = lstsq(design, target, lapack_driver='gelsy')[0]
        change = solution[:-6].reshape(n, 3)
        change[[0, 1, -2, -1]] = 0
        delta_root[ix] += change
        photo = camera.project((points + change[:, None])/scale, ix) - uv
        records.append(dict(name=event['name'], source_s=[float(off), float(on)],
                            peak_shift_m=float(np.linalg.norm(change, axis=1).max()),
                            p90_projection_shift_px=float(np.percentile(np.linalg.norm(photo, axis=2), 90)),
                            max_projection_shift_px=float(np.linalg.norm(photo, axis=2).max())))
    dest = path.with_name(version + '.npz')
    write_packet(dest, **dict(packet, pelvis_world_m=packet['pelvis_world_m']+delta_root,
                              flight_contact_parent_sha256=_sha256(path), flight_contact_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem + '_phase.npz')) as archive:
        write_packet(dest.with_name(version + '_phase.npz'), **dict(archive))
    log(out, 'source_blade_flight_boundaries', sha256=_sha256(dest), records=records)
    return dest


def airborne_curve(reg,out,path,reads,version,*,flight_names=None):
    """Put the whole mass model on a ballistic arc during the photographed airborne core."""
    from scipy.interpolate import CubicHermiteSpline
    from .programme_boot_ground import heights
    from .programme_world_motion import quarter_translation_basis

    record,pts,_,cam=calibration(reg)
    fn=ProgrammeMotion(path);p=fn.packet
    doc=json.loads(reads.read_text(encoding='utf8'))
    if str(p['source_sha256'])!=doc['source_sha256'] or doc['source_sha256']!=record['source']['sha256']:
        raise ValueError('Flight brackets and motion use different sources')
    events=doc['flights']
    if flight_names is not None:
        if str(p.get('ballistic_reads_sha256',''))!=_sha256(reads):
            raise ValueError('A selective flight refit requires a previous fit to the same brackets')
        selected=set(flight_names)
        events=[event for event in events if event['name'] in selected]
        if not events or {event['name'] for event in events}!=selected:raise ValueError('Unknown flight selection')
    np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(p['time_base'],doc['time_base'])
    times=fn.times;between=.5*(times[1:]+times[:-1])
    move=np.zeros((len(times),3));velocity=np.zeros_like(move);midpoints=np.zeros((len(between),3))
    g=np.array([0.,0.,-9.80665]);records=[]
    mass_ids=p['mass_ids']
    def centre_speed(t):
        st,vel,omega,_=fn.velocities(t)
        lever=(st['rotations'][:,mass_ids]@p['mass_offsets'][:,:,None])[...,0]
        derivative=(vel[:,mass_ids]+np.cross(omega[:,mass_ids],lever)) * p['mass_fraction'][None,:,None]
        return st['com'],derivative.sum(1)
    for event in events:
        start,a=event['off'];b,end=event['on']
        if not start<a<b<end:
            raise ValueError('Expected disjoint takeoff and landing brackets')
        idx=np.flatnonzero((times>=start-1e-8)&(times<=end+1e-8))
        if not len(idx) or not np.all(cam.shot_ids[idx]==event['shot']):
            raise ValueError('A flight must stay within its photographed shot')
        c0,c1=fn([a,b])['com']
        initial=(c1-c0)/(b-a)-.5*g*(b-a)
        edge_lifts=[]
        def correction(t):
            elapsed=(t-a)[:,None];rc,vc=centre_speed(t)
            dp=c0+elapsed*initial+.5*elapsed**2*g-rc
            dv=initial+elapsed*g-vc
            up=(t-start)/(a-start);down=(end-t)/(end-b)
            u=np.clip(np.minimum(up,down),0,1);weight=u**3*(10-15*u+6*u*u)
            du=np.where((up<down)&(up<1),1/(a-start),np.where(down<1,-1/(end-b),0))
            dw=(30*u*u*(1-u)**2*du)[:,None]
            pos=weight[:,None]*dp;speed=weight[:,None]*dv+dw*dp
            for lo,hi,lift in edge_lifts:
                u=np.clip((t-lo)/(hi-lo),0,1)
                pos[:,2]+=16*lift*u**2*(1-u)**2
                speed[:,2]+=32*lift*u*(1-u)*(1-2*u)/(hi-lo)
            return pos,speed
        # The uncertain release/landing brackets may contain a grounded steel.
        # Keep both measured endpoints and their velocities; lift only the interior
        # of their blend when extrapolating the airborne arc would cross the ice.
        for lo,hi in ((start,a),(b,end)):
            sample=np.linspace(lo,hi,round((hi-lo)/.001)+1)
            shell,steel,_=heights(fn,sample)
            clearance=np.minimum(shell.min(1),steel.min(1))
            blend=correction(sample)[0][:,2]
            u=(sample-lo)/(hi-lo);shape=16*u**2*(1-u)**2
            base=np.minimum(0,np.interp(sample,[lo,hi],clearance[[0,-1]]))-.001
            inside=shape>.01
            lift=max(0,float(np.max((base-clearance-blend)[inside]/shape[inside])))
            edge_lifts.append((lo,hi,lift))
        move[idx],velocity[idx]=correction(times[idx])
        sub=np.flatnonzero((between>start)&(between<end))
        midpoints[sub]=correction(between[sub])[0]
        records.append(dict(name=event['name'],filmed_air_s=[a,b],transition_clearance_lift_m=[e[2] for e in edge_lifts],
                            max_native_root_change_m=float(np.linalg.norm(move[idx],axis=1).max())))
    # Preserve endpoint velocities everywhere, including the adjacent untouched support exposure.
    tangent=p.get('pelvis_velocity_offset_m_s',np.zeros_like(move))+velocity-np.gradient(move,times,axis=0,edge_order=2)
    bump=midpoints-CubicHermiteSpline(times,move,velocity)(between)
    mid=p.get('pelvis_midpoint_offset_m',np.zeros_like(midpoints))+bump
    dest=path.with_name(version+'.npz')
    update=dict(p,pelvis_world_m=p['pelvis_world_m']+move,pelvis_velocity_offset_m_s=tangent,
                pelvis_midpoint_offset_m=mid,ballistic_parent_sha256=_sha256(path),ballistic_reads_sha256=_sha256(reads))
    curve=ProgrammeMotion(update)
    quarters=p.get('pelvis_quarter_offset_m',np.zeros((len(times)-1,2,3))).copy()
    fractions=np.r_[1e-6,np.arange(1,32)/32,1-1e-6]
    design=np.stack([poly.deriv(2)(fractions) for poly in quarter_translation_basis()],axis=1)
    inv=np.linalg.pinv(design)
    for event in events:
        a,b=event['off'][1],event['on'][0]
        intervals=np.flatnonzero((times[:-1]>=a-1e-8)&(times[1:]<=b+1e-8))
        dt=np.diff(times)[intervals]
        samples=times[intervals,None]+dt[:,None]*fractions
        acc=curve.com_acceleration(samples.ravel()).reshape(len(intervals),len(fractions),3)
        quarters[intervals]+=(inv@(g-acc))*dt[:,None,None]**2
    update['pelvis_quarter_offset_m']=quarters
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    airborne_review(reg,dest,reads)
    log(out,'source_bracket_airborne_mass',parameter_sha256=_sha256(dest),flights=records)
    return dest


def airborne_review(reg, path, reads):
    """Measure the currently saved trajectory inside and on both sides of filmed flights."""
    from .programme_boot_ground import heights

    record, pts, _, cam = calibration(reg)
    motion = ProgrammeMotion(path)
    doc = json.loads(reads.read_text(encoding='utf8'))
    source = record['source']['sha256']
    if (source != doc['source_sha256'] or str(motion.packet['source_sha256']) != source
            or str(motion.packet['ballistic_reads_sha256']) != _sha256(reads)
            or str(motion.packet['camera_sha256']) != record['camera']['sha256']):
        raise ValueError('Flight review source, camera or photographed brackets differ')
    np.testing.assert_array_equal(pts, motion.packet['pts'])
    np.testing.assert_array_equal(motion.packet['time_base'], doc['time_base'])
    rows = []
    fractions = np.r_[1e-6, np.arange(1, 16)/16, 1-1e-6]
    g = np.array([0., 0., -9.80665])
    for event in doc['flights']:
        start, a = event['off']
        b, end = event['on']
        knots = np.flatnonzero((motion.times >= a-1e-8) & (motion.times <= b+1e-8))
        if (len(knots) < 2 or not np.all(cam.shot_ids[knots] == event['shot'])
                or not np.allclose(motion.times[knots[[0, -1]]], [a, b], rtol=0, atol=1e-8)):
            raise ValueError('Airborne core does not match native shot exposures')
        native = motion.times[knots]
        t = (native[:-1, None] + np.diff(native)[:, None]*fractions).ravel()
        residual = np.linalg.norm(motion.com_acceleration(t)-g, axis=1)
        minimum = []
        for lo, hi in ((start, a), (a, b), (b, end)):
            sample = np.linspace(lo, hi, round((hi-lo)/.001)+1)
            shell, rail, _ = heights(motion, sample)
            minimum.append(dict(source_s=[lo, hi], min_shell_m=float(shell.min()), min_rail_m=float(rail.min())))
        rows.append(dict(name=event['name'], filmed_air_s=[a, b], samples=len(t),
                         acceleration_error_m_s2_p50_p95_max=np.percentile(residual, [50, 95, 100]).tolist(),
                         release_air_landing_clearance=minimum))
    report = dict(source_sha256=source, parameter_sha256=_sha256(path), reads_sha256=_sha256(reads), flights=rows)
    detail = path.with_suffix('')
    detail.mkdir(exist_ok=True)
    (detail/'airborne_mass_review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    return report


def blend_contact_approaches(reg, out, path, reads, version):
    """Connect measured ground-side motion to the existing ballistic core at its actual speed."""
    from scipy.interpolate import CubicHermiteSpline

    record, pts, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    p = motion.packet
    doc = json.loads(reads.read_text(encoding='utf8'))
    if (str(p['ballistic_reads_sha256']) != _sha256(reads)
            or str(p['source_sha256']) != doc['source_sha256']
            or record['source']['sha256'] != doc['source_sha256']
            or str(p['camera_sha256']) != record['camera']['sha256']):
        raise ValueError('Contact approach and fitted flight brackets differ')
    np.testing.assert_array_equal(pts, p['pts'])
    np.testing.assert_array_equal(doc['time_base'], p['time_base'])
    times = motion.times
    move = np.zeros((len(times), 3))
    speed = np.zeros_like(move)
    mid = np.zeros_like(move[:-1])
    intervals = []
    ids = p['mass_ids']

    def centre(t):
        state, v, omega, _ = motion.velocities(t)
        arm = (state['rotations'][:, ids] @ p['mass_offsets'][:, :, None])[..., 0]
        w = p['mass_fraction'][None, :, None]
        return state['com'], ((v[:, ids] + np.cross(omega[:, ids], arm)) * w).sum(1)

    for event in doc['flights']:
        for start, end in (event['off'], event['on']):
            ix = np.flatnonzero((times >= start-1e-8) & (times <= end+1e-8))
            np.testing.assert_allclose(times[ix[[0, -1]]], [start, end], atol=1e-8, rtol=0)
            if len(ix) < 3 or not np.all(camera.shot_ids[ix] == event['shot']):
                raise ValueError('Contact approach leaves the measured shot')
            edge = times[ix[[0, -1]]]
            c, v = centre(edge)
            target = CubicHermiteSpline(edge, c, v)
            native = times[ix]
            old, rate = centre(native)
            move[ix] = target(native)-old
            speed[ix] = target(native, 1)-rate
            middle = (native[:-1]+native[1:])*.5
            mid[ix[:-1]] = target(middle)-centre(middle)[0]
            intervals.append((ix[:-1], target))

    # The representation adds source-quarter and midpoint offsets to a Hermite
    # root curve. Change only the support brackets and keep their boundary jets.
    gradient = np.gradient(move, times, axis=0, edge_order=2)
    mid -= CubicHermiteSpline(times, move, speed)((times[:-1]+times[1:])*.5)
    update = dict(p, pelvis_world_m=p['pelvis_world_m']+move,
                  pelvis_velocity_offset_m_s=p.get('pelvis_velocity_offset_m_s', 0)+speed-gradient,
                  pelvis_midpoint_offset_m=p.get('pelvis_midpoint_offset_m', 0)+mid,
                  contact_approach_parent_sha256=_sha256(path))
    curve = ProgrammeMotion(update)
    quarters = p.get('pelvis_quarter_offset_m', np.zeros((len(times)-1, 2, 3))).copy()
    for ix, target in intervals:
        sample = times[ix, None] + np.diff(times)[ix, None]*np.array([.25, .75])
        quarters[ix] += (target(sample.ravel())-curve(sample.ravel())['com']).reshape(-1, 2, 3)
    update['pelvis_quarter_offset_m'] = quarters
    dest = path.with_name(version+'.npz')
    write_packet(dest, **update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as archive:
        write_packet(dest.with_name(version+'_phase.npz'), **dict(archive))
    log(out, 'continuous_flight_contact_approaches', parameter_sha256=_sha256(dest),
        max_shift_m=float(np.linalg.norm(move, axis=1).max()))
    return dest


def conserve_subframe_mass(reg, out, path, reads, version):
    """Fit the airborne COM at the finer time scale of an articulated skate contact curve."""
    from scipy.interpolate import CubicHermiteSpline

    record, pts, _, cam = calibration(reg)
    motion = ProgrammeMotion(path)
    p = motion.packet
    doc = json.loads(reads.read_text(encoding='utf8'))
    if (str(p['ballistic_reads_sha256']) != _sha256(reads) or str(p['source_sha256']) != doc['source_sha256']
            or record['source']['sha256'] != doc['source_sha256'] or str(p['camera_sha256']) != record['camera']['sha256']):
        raise ValueError('Airborne centre of mass and photographed brackets differ')
    np.testing.assert_array_equal(pts, p['pts'])
    np.testing.assert_array_equal(doc['time_base'], p['time_base'])
    if (np.any(p['contact_curve_root_delta']) or np.any(p['contact_curve_root_rate'])
            or 'contact_curve_root_acceleration' in p):
        raise ValueError('An independent root contact correction already exists')
    ticks = [p['contact_curve_pts']]
    gravity = np.array([0., 0., -9.80665])
    tb = p['time_base'][0]/p['time_base'][1]
    eighth = np.diff(pts)[0]//8
    if eighth == 0 or not np.all(np.diff(pts) == 8*eighth):
        raise ValueError('Airborne eighth-exposure timing is unavailable')
    flights = []
    zero = np.zeros(3)
    for event in doc['flights']:
        start, a = event['off']
        b, end = event['on']
        core = (motion.times >= a-1e-8) & (motion.times <= b+1e-8)
        if not start<a<b<end or core.sum()<3 or not np.all(cam.shot_ids[core]==event['shot']):
            raise ValueError('A photographed air interval must be inside its shot')
        ticks.append(np.arange(round(start/tb), round(end/tb)+1, eighth))
        centres, rates = motion.com_position_velocity([a,b])
        v0 = (centres[1]-centres[0])/(b-a)-.5*gravity*(b-a)
        # Only the tangent must join the airborne arc. Keep the support-side
        # curve and its endpoints rather than extrapolating free fall onto the ice.
        entry = CubicHermiteSpline([start,a], [zero,zero], [zero,v0-rates[0]])
        exit_curve = CubicHermiteSpline([b,end], [zero,zero], [v0+(b-a)*gravity-rates[1],zero])
        flights.append((start,a,b,end,centres[0],v0,entry,exit_curve))

    def correction(t, order):
        result = np.zeros((len(t),3))
        for start,a,b,end,c0,v0,entry,exit_curve in flights:
            for use, blend in [((start<=t)&(t<a),entry), ((b<t)&(t<=end),exit_curve)]:
                result[use] = blend(t[use],order)
            use = (a<=t)&(t<=b)
            if not use.any():
                continue
            elapsed = (t[use]-a)[:,None]
            if order==0:
                result[use] = c0+elapsed*v0+.5*elapsed**2*gravity-motion(t[use])['com']
            elif order==1:
                result[use] = v0+elapsed*gravity-motion.com_position_velocity(t[use])[1]
            else:
                result[use] = gravity-motion.com_acceleration(t[use])
        return result

    clock = np.unique(np.concatenate(ticks))
    clock = np.union1d(clock, pts[(pts>=clock[0])&(pts<=clock[-1])])
    t = clock*float(p['time_base'][0])/p['time_base'][1]
    times = motion.times
    dp, dv = correction(times,0), correction(times,1)
    native = CubicHermiteSpline(times,dp,dv)
    delta, rate = correction(t,0)-native(t), correction(t,1)-native(t,1)
    delta[np.isin(clock,pts)] = 0.
    left = np.nextafter(t[:-1], t[1:])
    right = np.nextafter(t[1:], t[:-1])
    accel = np.stack([correction(v,2)-native(v,2) for v in (left,right)], axis=1)
    old = p['contact_curve_pts']
    old_time = old*float(p['time_base'][0])/p['time_base'][1]
    local = CubicHermiteSpline(old_time, p['contact_curve_quat_delta'], p['contact_curve_quat_rate'])
    inside = (clock>=old[0])&(clock<=old[-1])
    dq = np.zeros((len(clock),*p['contact_curve_quat_delta'].shape[1:]))
    qr = dq.copy()
    dq[inside], qr[inside] = local(t[inside]), local(t[inside],1)
    dq[np.isin(clock,pts)] = 0.
    update = dict(p, pelvis_world_m=p['pelvis_world_m']+dp,
                  pelvis_velocity_offset_m_s=p['pelvis_velocity_offset_m_s']+dv-np.gradient(dp,times,axis=0,edge_order=2),
                  contact_curve_pts=clock, contact_curve_quat_delta=dq,contact_curve_quat_rate=qr,
                  contact_curve_root_delta=delta,contact_curve_root_rate=rate,contact_curve_root_acceleration=accel,
                  subframe_ballistic_parent_sha256=_sha256(path),subframe_ballistic_reads_sha256=_sha256(reads))
    ProgrammeMotion(update)
    dest = path.with_name(version+'.npz')
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as z:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(z))
    log(out,'subframe_airborne_mass',parameter_sha256=_sha256(dest),max_native_shift_m=float(np.linalg.norm(dp,axis=1).max()))
    return dest


def review(reg, path, reads):
    from .programme_world_review import segment_error

    doc = json.loads(reads.read_text(encoding='utf8'))
    record, pts, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    np.testing.assert_array_equal(pts, motion.packet['pts'])
    if (str(motion.packet['flight_contact_reads_sha256']) != _sha256(reads) or
            str(motion.packet['source_sha256']) != doc['source_sha256'] or record['source']['sha256'] != doc['source_sha256']):
        raise ValueError('Flight review input mismatch')
    samples = []
    for event in doc['flights']:
        for row in event['rows']:
            with np.load(path.with_suffix('') / (event['shot'] + '.npz')) as shot:
                ix = np.flatnonzero(shot['pts'] == row['pts'])
                if len(ix) != 1 or camera.shot_ids[np.searchsorted(pts, row['pts'])] != event['shot']:
                    raise ValueError('Unknown jump steel source exposure')
                steel = shot['skate6_uv'][ix[0], ('left', 'right').index(row['foot']), 3:]
            sample = np.linspace(*row['segment_uv'], 5)
            samples.append(dict(row, name=event['name'], error_px=float(segment_error(steel, sample))))
    report = dict(parameter_sha256=_sha256(path), source_sha256=doc['source_sha256'],
                  reads_sha256=_sha256(reads), steel=samples)
    (path.with_suffix('')/'jump_contact_review.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def place_confirmed_plants(reg,out,path,reads,flights,version,*,track_visible_boot=False,preserve_spin_pose=False):
    """Place a filmed support edge by articulating the leg before adjusting the common root."""
    from .programme_world_ik import planted_leg
    from .programme_world_motion import evaluate_fk,quat_matrices,make_quat

    record,pts,_,cam=calibration(reg);fn=ProgrammeMotion(path);p=fn.packet
    doc=json.loads(reads.read_text(encoding='utf8'));timing=json.loads(flights.read_text(encoding='utf8'))
    if record['source']['sha256']!=doc['source_sha256'] or doc['source_sha256']!=timing['source_sha256'] or str(p['source_sha256'])!=doc['source_sha256']:
        raise ValueError('Plant and air measurements must use the same film as the motion')
    np.testing.assert_array_equal(pts,p['pts'])
    root=p['pelvis_world_m'].copy();q=p['local_quaternion'].copy();t=fn.times;reports=[]
    airborne={e['name']:(e['off'][1],e['on'][0]) for e in timing['flights']}
    events=[(event,airborne[event['name']]) for event in doc.get('jumps',[])]
    events.extend((event,None) for event in doc.get('spins',[]))
    if not events:raise ValueError('No filmed support actions')
    for event,flight in events:
        for contact in event['ground']:
            a,b=contact['range'];side=('left','right').index(contact['side'])
            start,end=a-.12,b+.12
            for first,last in ([flight] if flight is not None else airborne.values()):
                if b<=first:end=min(end,first-.02)
                elif a>=last:start=max(start,last+.02)
                else:raise ValueError('Measured support overlaps a confirmed airborne exposure')
            ids=np.flatnonzero((t>=start-1e-8)&(t<=end+1e-8));clock=t[ids]
            if not np.all(cam.shot_ids[ids]==event['shot']):raise ValueError('Contact margin crosses a cut')
            state=fn(clock);leg=quat_matrices(q[ids]);pos=state['joints'];rot=state['rotations']
            if flight is None:
                pos,rot,current_boot,_=evaluate_fk(root[ids],leg,p,p['mount_local_m'])
                state['skates']=current_boot
            z=state['skates'][:,side,3:,2].min(1)
            on=(clock>=a-1e-8)&(clock<=b+1e-8)
            weight=np.clip(np.minimum((clock-start)/(a-start),(end-clock)/(end-b)),0,1)
            weight=weight**3*(10-15*weight+6*weight**2)
            down=np.interp(clock,clock[on],z[on])*weight
            target=np.zeros((len(clock),3));target[:,2]=down
            common=np.zeros_like(target)
            if track_visible_boot:
                from scipy.ndimage import gaussian_filter1d
                # The actual boot centre can move along the viewing ray while
                # the runner settles on the ice. Use fit exposures only.
                centre=state['skates'][:,side,:3].mean(1)
                scale=cam.info['metres_per_scene_unit']
                image,jac=cam.with_jacobian(centre[:,None]/scale,ids)
                J=jac[:,0]/scale
                observed=[row for row in doc['samples'] if row['shot']==event['shot']
                          and row['foot']==contact['side'] and row['role']=='fit'
                          and pts[ids[0]]<=row['pts']<=pts[ids[-1]]]
                desired=np.zeros_like(image[:,0])
                if observed:
                    observed.sort(key=lambda r:r['pts'])
                    where=np.searchsorted(pts[ids],[r['pts'] for r in observed])
                    np.testing.assert_array_equal(pts[ids[where]],[r['pts'] for r in observed])
                    err=np.asarray([r['centre'] for r in observed])-image[where,0]
                    desired=np.stack([np.interp(clock,clock[where],v) for v in err.T],axis=1)
                    if flight is None:
                        near=np.min(abs(clock[:,None]-clock[where]),axis=1)
                        desired*=np.exp(-(near/.15)**2)[:,None]
                plane=J[:,:,:2]
                rhs=desired*weight[:,None]+J[:,:,2]*down[:,None]
                # A finite lateral prior limits depth drift in end-on views.
                normal=plane.swapaxes(1,2)@plane+np.eye(2)*(4.5/.12)**2
                shift=np.linalg.solve(normal,plane.swapaxes(1,2)@rhs[:,:,None])[:,:,0]
                shift=gaussian_filter1d(shift,1.35,axis=0,mode='nearest')
                shift*=np.minimum(1.,.15/np.maximum(np.linalg.norm(shift,axis=1),1e-9))[:,None]
                target[:,:2]=-shift*weight[:,None]
            if flight is None:
                from scipy.ndimage import gaussian_filter1d
                from .programme_world_player import equipment
                # A planted spin can have a correctly shaped crouch at an
                # incorrect depth. Move the whole athlete smoothly before
                # asking the hip and knee to supply any remaining reach.
                other=1-side
                free_shell=pos[:,7+other,None]+np.einsum('nij,vj->nvi',rot[:,7+other],equipment(p)[other])
                clear=free_shell[:,:,2].min(1)
                lower=np.minimum(np.maximum(down,0.),gaussian_filter1d(np.maximum(down,0.)*.90,3.2))
                if preserve_spin_pose:
                    lower=down.copy()
                lower=np.minimum(lower,np.maximum(0.,clear-.001))
                common[:,2]=-lower
                share=np.divide(lower,down,out=np.zeros_like(lower),where=down>.0001)
                common[:,:2]=gaussian_filter1d(-target[:,:2]*share[:,None],3.2,axis=0)*weight[:,None]
                if preserve_spin_pose:
                    common[:,:2]=-target[:,:2]
                root[ids]+=common
            changed=leg.copy()
            for k,R in zip((1+side,4+side,7+side),planted_leg(leg,rot,pos,p['rest'],side,target+common,
                    keep_knee_branch=preserve_spin_pose and flight is None),strict=True):
                changed[:,k]=R
            changed[weight<1e-7]=leg[weight<1e-7]
            _,_,gear,_=evaluate_fk(root[ids],changed,p,p['mount_local_m'])
            missed=gear[:,side,3:,2].min(1)-(z-down)
            # A fully extended leg has no additional reach. Translate only
            # that residual without lowering the other runner through the ice.
            other=gear[:,1-side,3:,2].min(1);shift=np.minimum(missed,np.maximum(0,other+.001))
            root[ids,2]-=shift
            moved=make_quat(changed);q[ids]=np.where((q[ids]*moved).sum(2,keepdims=True)<0,-moved,moved)
            reports.append(dict(name=event['name'],side=side,source_s=[a,b],peak_native_rail_adjustment_m=float(np.max(abs(down))),
                                max_common_vertical_shift_m=float(np.max(abs(shift)))))
    dest=path.with_name(version+'.npz');write_packet(dest,**dict(p,pelvis_world_m=root,local_quaternion=q,
                        plant_parent_sha256=_sha256(path),plant_ground_reads_sha256=_sha256(reads)))
    with np.load(path.with_name(path.stem+'_phase.npz')) as s:write_packet(dest.with_name(version+'_phase.npz'),**dict(s))
    log(out,'confirmed_skate_edge_height',parameter_sha256=_sha256(dest),contacts=reports)
    return dest


def plant_review(reg,path,reads):
    from .programme_world_review import segment_error

    record,pts,_,cam=calibration(reg)
    doc=json.loads(reads.read_text(encoding='utf8'))
    fn=ProgrammeMotion(path)
    np.testing.assert_array_equal(fn.packet['pts'],pts)
    if (record['source']['sha256']!=doc['source_sha256'] or str(fn.packet['source_sha256'])!=doc['source_sha256']
            or str(fn.packet['camera_sha256'])!=record['camera']['sha256']):
        raise ValueError('Jump contact check uses a different filmed clock')
    digest=_sha256(path)
    rows=[]
    for src in doc['samples']:
        with np.load(path.with_suffix('')/(src['shot']+'.npz')) as z:
            if (str(z['parameter_sha256'])!=digest or str(z['camera_sha256'])!=record['camera']['sha256']
                    or str(z['source_sha256'])!=doc['source_sha256']):
                raise ValueError('Contact measurements refer to a different projection')
            i=np.searchsorted(z['pts'],src['pts'])
            if i>=len(z['pts']) or z['pts'][i]!=src['pts']:
                raise ValueError('Missing filmed jump contact')
            uv=z['skate6_uv'][i,('left','right').index(src['foot'])]
        row=dict(src,centre_error_px=float(np.linalg.norm(uv[:3].mean(0)-src['centre'])))
        if 'steel' in src:
            row['steel_error_px']=float(segment_error(uv[3:],np.linspace(*src['steel'],5)))
        rows.append(row)
    contacts=[]
    for event in [*doc.get('jumps',[]),*doc.get('spins',[])]:
        for action in event['ground']:
            a,b=action['range']
            t=np.arange(round(a*200),round(b*200)+1)/200
            s=('left','right').index(action['side'])
            z=fn(t)['skates'][:,s,3:,2].min(1)
            contacts.append(dict(action,name=event['name'],samples=len(t),min_m=float(z.min()),
                                 max_m=float(z.max()),median_abs_m=float(np.median(abs(z)))))
    report=dict(parameter_sha256=digest,source_sha256=doc['source_sha256'],reads_sha256=_sha256(reads),
                source_readings=reads.name,camera_sha256=record['camera']['sha256'],
                rows=rows,contacts=contacts)
    filename='spin_plant_review.json' if doc.get('spins') else 'jump_plant_review.json'
    (path.with_suffix('')/filename).write_text(json.dumps(report,indent=2),encoding='utf8')
    return report
