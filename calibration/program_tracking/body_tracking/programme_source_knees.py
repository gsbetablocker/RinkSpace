"""Fit photographed knee paths and boot centres on the continuous native leg chains."""
import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from .action_clip_input import _sha256
from .programme_pivot_motion import ease
from .programme_seed import log, write_packet
from .programme_world_fit import calibration
from .programme_world_ik import planted_leg, unit
from .programme_world_motion import ProgrammeMotion, evaluate_fk, make_quat, quat_matrices, quarter_translation_basis


def _targets(samples, field, times, native_pts, named, centre):
    """Interpolate only fitting observations with the same number of visible parts."""
    rows = [q for q in samples if q['role'] == 'fit']
    index = np.searchsorted(native_pts, [q['pts'] for q in rows])
    np.testing.assert_array_equal(native_pts[index], [q['pts'] for q in rows])
    observed = {i: np.array(q[field], float) for i, q in zip(index, rows, strict=True)}
    result = [(i, xy, 1.) for i, xy in observed.items()]
    for count in (1, 2):
        ids = [i for i in observed if len(observed[i]) == count]
        if len(ids) < 2:
            continue
        positions = np.stack([observed[i] for i in ids])
        if not named and count == 2:
            positions = np.take_along_axis(positions, np.argsort(positions[:, :, 0])[:, :, None], axis=1)
        # Subtract the measured-camera motion of the trunk before interpolating
        # an extremity. A short, fast pan need not be linear in pixel space.
        curve = PchipInterpolator(times[ids], positions-centre[ids,None])
        for a, b in zip(ids, ids[1:]):
            if times[b]-times[a] > .10:
                continue
            for i in range(a+1, b):
                if i not in observed:
                    result.append((i, curve(times[i])+centre[i], .44))
    if named and len({len(v) for v in observed.values()})>1:
        ids=sorted(observed)
        first=PchipInterpolator(times[ids],np.stack([observed[i][0] for i in ids])-centre[ids])
        covered={i for i,_,_ in result}
        for a,b in zip(ids,ids[1:]):
            if times[b]-times[a]>.10:continue
            for i in range(a+1,b):
                if i not in covered:
                    result.append((i,(first(times[i])+centre[i])[None],.55))
    return result


def _support_seed(packet, state, original, pixels, camera, ii, t, landmarks, shoes, scale, smooth_pose, contact):
    """Follow the photographed supporting skate through an anatomical-ID switch."""
    j, r, gear = (state[k] for k in ('joints','rotations','skates'))
    clock=packet['pts'][ii]
    samples=[]
    for q in shoes:
        if q['role']!='fit' or not q.get('names'):
            continue
        i=np.searchsorted(clock,q['pts']);first=int(q['names'][0]=='right')
        xy=np.asarray(q['boot_centres'])
        order=[first,1-first][:len(xy)]
        same=np.linalg.norm(pixels[i,2+np.array(order)]-xy,axis=1).mean()
        other=np.linalg.norm(pixels[i,3-np.array(order)]-xy,axis=1).mean()
        if abs(other-same)>8:
            samples.append((t[i],float(other<same)))
    # In an unlabelled two-foot passage the shoes can exchange image order
    # while they meet. Return to their known later assignment at their
    # closest approach, avoiding a blend between visibly separated boots.
    samples=[(t[0],0.),*sorted(samples),(t[-1],0.)]
    knots=[];values=[]
    for (a,x),(b,y) in zip(samples,samples[1:]):
        knots.append(a);values.append(x)
        if x!=y and b-a>.14:
            ids=np.flatnonzero((t>a+.03)&(t<b-.03))
            separation=np.linalg.norm(pixels[ids,2]-pixels[ids,3],axis=1)
            centre=t[ids[separation.argmin()]]
            knots.extend([max(a+.001,centre-.028),min(b-.001,centre+.028)]);values.extend([x,y])
    knots.append(t[-1]);values.append(0.)
    swap=PchipInterpolator(knots,values)(t).clip(0,1)
    seed=original.copy();ankles=j[:,7:9].copy();angles=r[:,7:9].copy()
    mount=packet['mount_local_m']
    for side in (0,1):
        other=1-side
        alignment=Rotation.align_vectors(mount[other]-mount[other].mean(0),mount[side]-mount[side].mean(0))[0].as_matrix()
        dest=r[:,7+other]@alignment
        dr=Rotation.from_matrix(r[:,7+side].swapaxes(-1,-2)@dest).as_rotvec()
        angles[:,side]=r[:,7+side]@Rotation.from_rotvec(dr*swap[:,None]).as_matrix()
        centre=(1-swap[:,None])*gear[:,side,:3].mean(1)+swap[:,None]*gear[:,other,:3].mean(1)
        ankles[:,side]=centre-angles[:,side]@mount[side,:3].mean(0)
        # Match the height of the filmed rail even when the two fitted mounts
        # have slightly different rocker shapes.
        target_z=(1-swap)*gear[:,side,3:,2].min(1)+swap*gear[:,other,3:,2].min(1)
        if contact is not None and side==int(contact['support']=='right'):
            a,b=contact['named_source_s']
            grounded=ease((t-a+.12)/.12)*ease((b+.12-t)/.12)
            target_z*=1-grounded
        rail=ankles[:,side,None]+np.einsum('tij,kj->tki',angles[:,side],mount[side,3:])
        ankles[:,side,2]+=target_z-rail[:,:,2].min(1)
        hip,knee,ankle=1+side,4+side,7+side
        thigh,hinge,_=planted_leg(original,r,j,packet['rest'],side,j[:,ankle]-ankles[:,side])
        upper=r[:,0]@thigh
        direction=unit(ankles[:,side]-j[:,hip])
        deltas=np.radians(np.arange(-180,181,8))
        turns=Rotation.from_rotvec((direction[:,None]*deltas[None,:,None]).reshape(-1,3)).as_matrix().reshape(len(t),len(deltas),3,3)
        candidates=turns@upper[:,None]
        xyz=j[:,hip,None]+candidates@(packet['rest'][knee]-packet['rest'][hip])
        uv=camera.project(xyz/scale,ii)
        targets=[]
        for q in landmarks:
            if q['role']!='fit' or not q.get('names') or ('left','right')[side] not in q['names'][:len(q['uv'])]:
                continue
            i=np.searchsorted(clock,q['pts']);targets.append((i,q['uv'][q['names'].index(('left','right')[side])]))
        ids,read=zip(*sorted(targets))
        goal=np.column_stack([np.interp(t,t[list(ids)],v) for v in np.asarray(read).T])
        near=np.min(abs(t[:,None]-t[list(ids)]),axis=1)
        cost=np.exp(-(near/.08)**2)[:,None]*(np.linalg.norm(uv-goal[:,None],axis=2)/9)**2
        cost+=((deltas[None,:])/.95)**2
        penalty=(np.angle(np.exp(1j*(deltas[:,None]-deltas[None,:])))/.23)**2
        if smooth_pose:
            hips=(r[:,0,None].swapaxes(-1,-2)@candidates).reshape(len(t),len(deltas),9)
            feet=((candidates@hinge[:,None]).swapaxes(-1,-2)@angles[:,side,None]).reshape(len(t),len(deltas),9)
        parent=np.zeros(cost.shape,int);last=cost[0].copy()
        for i in range(1,len(t)):
            transition=penalty
            if smooth_pose:
                # A slowly changing swivel offset can still carry the limb
                # through a frame flip when its reference bend plane turns.
                # Penalise changes of the actual local hip and ankle frames.
                hip_step=np.maximum(0.,3.-hips[i-1]@hips[i].T)
                foot_step=np.maximum(0.,3.-feet[i-1]@feet[i].T)
                transition=.10*penalty+16*(hip_step+foot_step)+180*(hip_step**2+foot_step**2)
            choices=last[:,None]+transition;parent[i]=choices.argmin(0);last=cost[i]+choices.min(0);last-=last.min()
        ix=np.empty(len(t),int);ix[-1]=last.argmin()
        for i in range(len(t)-1,0,-1):ix[i-1]=parent[i,ix[i]]
        # The exit in its original assignment remains an ordinary source fit.
        strength=ease(np.minimum(t-t[0],t[-1]-t)/.22)
        turn=Rotation.from_rotvec(direction*(deltas[ix]*strength)[:,None]).as_matrix()
        upper=turn@upper
        seed[:,hip]=r[:,0].swapaxes(-1,-2)@upper;seed[:,knee]=hinge
        seed[:,ankle]=(upper@hinge).swapaxes(-1,-2)@angles[:,side]
    return seed,ankles,angles


def _match_mass_height(reference, packet, changed):
    """Match the previously verified vertical COM curve, including its native tangents."""
    times=reference.times
    ids=np.flatnonzero(maximum_filter1d(changed.astype(int),size=7,mode='constant'))
    if not len(ids):return
    t=times[ids]
    initial=ProgrammeMotion(packet)
    z0,v0=reference.com_height_velocity(t);z,v=initial.com_height_velocity(t)
    dp=np.zeros(len(times));dp[ids]=z0-z
    packet['pelvis_world_m'][:,2]+=dp
    tangent=packet.get('pelvis_velocity_offset_m_s',np.zeros((len(times),3))).copy()
    tangent[:,2]-=np.gradient(dp,times,edge_order=2);tangent[ids,2]+=v0-v
    packet['pelvis_velocity_offset_m_s']=tangent
    intervals=ids[:-1][np.diff(ids)==1];dt=np.diff(times)[intervals]
    midpoint=times[intervals]+dt*.5
    mid=packet.get('pelvis_midpoint_offset_m',np.zeros((len(times)-1,3))).copy()
    mid[intervals,2]+=reference(midpoint)['com'][:,2]-ProgrammeMotion(packet)(midpoint)['com'][:,2]
    packet['pelvis_midpoint_offset_m']=mid
    fractions=np.r_[1.e-6,np.arange(1,32)/32,1.-1.e-6]
    design=np.stack([poly.deriv(2)(fractions) for poly in quarter_translation_basis()],axis=1)
    model=ProgrammeMotion(packet)
    controls=packet.get('pelvis_quarter_offset_m',np.zeros((len(times)-1,2,3))).copy()
    for start in range(0,len(intervals),8):
        ix=intervals[start:start+8];d=np.diff(times)[ix]
        s=(times[ix,None]+d[:,None]*fractions).ravel()
        acc=reference.com_acceleration(s)[:,2]-model.com_acceleration(s)[:,2]
        controls[ix,:,2]+=(acc.reshape(len(ix),-1)@np.linalg.pinv(design).T)*d[:,None]**2
    packet['pelvis_quarter_offset_m']=controls


def _leg_sections(packet):
    """Cross sections of the fitted athlete's medial leg surfaces in rest space."""
    from types import SimpleNamespace
    from .body_prior import SMPLX_MODEL
    from .programme_anatomy import skin_assignment
    with np.load(SMPLX_MODEL) as mesh:
        skin=mesh['v_template']+np.einsum('vck,k->vc',mesh['shapedirs'][:,:,:10],packet['betas'])
        labels=skin_assignment(SimpleNamespace(weights=mesh['weights']))
    result=[]
    for start,end in ((1,4),(4,7)):
        centres=[];bases=[]
        for s in (0,1):
            pts=skin[np.isin(labels,[1+s,4+s,7+s])]-packet['rest'][start+s]
            bone=packet['rest'][end+s]-packet['rest'][start+s];length=np.linalg.norm(bone)
            axis=bone/length
            across=unit(np.array([1.,0.,0.])-axis*axis[0])
            basis=np.stack((across,np.cross(axis,across),axis),axis=1)
            local=pts@basis;C=[];B=[]
            for q in np.linspace(.13,.96,8):
                near=np.argsort(abs(local[:,2]-q*length))[:36]
                low,high=np.quantile(local[near,:2],[.035,.965],axis=0)
                centre=np.r_[.5*(low+high),q*length]
                # Use an inscribed section for the differentiable clearance
                # prior. Actual closed skin is still checked on every exposure.
                radii=np.r_[.46*(high-low),length*.085]
                C.append(basis@centre);B.append(basis*radii)
            centres.append(C);bases.append(B)
        result.append((np.asarray(centres),np.asarray(bases)))
    return result


def continuous_support(reg,out,path,roles,version,*,preserve_reach=False,subdivision=8,match_midpoint=False,
                       preserve_free_extension=False):
    """Keep the filmed rail on the ice between exposures while preserving the measured-dynamics fit."""
    doc=json.loads(roles.read_text(encoding='utf8'))
    record,pts,_,camera=calibration(reg);motion=ProgrammeMotion(path);p=motion.packet
    if ('contact_curve_pts' in p or str(p['knee_roles_sha256'])!=_sha256(roles) or
            doc['source_sha256']!=str(p['source_sha256']) or doc['source_sha256']!=record['source']['sha256'] or
            str(p['camera_sha256'])!=record['camera']['sha256']):
        raise ValueError('Continuous support requires the native fit to the same photographed stance')
    np.testing.assert_array_equal(pts,p['pts']);np.testing.assert_array_equal(doc['time_base'],p['time_base'])
    a,b=doc['named_source_s'];right=int(doc['support']=='right')
    native=np.flatnonzero((motion.times>=a-.16)&(motion.times<=b+.16))
    if not np.all(camera.shot_ids[native]==doc['samples'][0]['shot']):
        raise ValueError('The photographed supporting leg crosses a camera cut')
    # Source PTS, including every original exposure exactly.
    knots=pts[native]
    if not isinstance(subdivision,int) or subdivision<1 or np.any(np.diff(knots)%subdivision):
        raise ValueError('Support controls must use distinct integer source ticks')
    clock=np.r_[np.rint(knots[:-1,None]+np.diff(knots)[:,None]*np.arange(subdivision)/subdivision).astype(int).ravel(),knots[-1]]
    t=clock*float(p['time_base'][0])/p['time_base'][1]
    active=ease((t-a+.10)/.10)*ease((b+.10-t)/.10);live=active>0
    state=motion(t);j,r,gear=(state[k] for k in ('joints','rotations','skates'))
    raw=motion.rot(t);original=quat_matrices(raw/np.linalg.norm(raw,axis=2,keepdims=True))
    local=original.copy();root=state['joints'][:,0].copy();z0=state['com'][:,2]
    wanted=np.zeros((len(t),2,3));wanted[:,right,2]=-active*gear[:,right,3:,2].min(1)
    move=np.zeros_like(root);bones=np.array([1,2,4,5,7,8])
    span=j[:,7+right]-j[:,1+right];radius=np.linalg.norm(span[:,:2],axis=1);length2=(span*span).sum(1)
    leg_length=np.linalg.norm(p['rest'][4+right]-p['rest'][1+right])+np.linalg.norm(p['rest'][7+right]-p['rest'][4+right])
    extended=ease((np.sqrt(length2)/leg_length-.80)/.15)
    if preserve_free_extension:
        free=1-right
        free_span=j[:,7+free]-j[:,1+free]
        free_length=np.linalg.norm(free_span,axis=1)
        links=sum(np.linalg.norm(p['rest'][child]-p['rest'][parent]) for child,parent in ((4+free,1+free),(7+free,4+free)))
        floating=ease((gear[:,free,3:,2].min(1)-.03)/.07)
        free_weight=floating*ease((free_length/links-.85)/.10)
    def set_pose(z_shift):
        move[:,2]=z_shift
        if preserve_reach:
            # A nearly extended support leg cannot keep lengthening to lower
            # its steel. Move the pelvis toward that skate in the ice plane.
            # Preserve the opposite skate through its own exact leg chain.
            vertical=span[:,2]+wanted[:,right,2]-move[:,2]
            need=radius-np.sqrt(np.maximum(0.,length2-vertical**2))
            move[:,:2]=unit(span[:,:2])*(extended*np.clip(need,-.045,.045))[:,None]
            move[~live,:2]=0
        for side in (0,1):
            chain=(1+side,4+side,7+side)
            shift=move-wanted[:,side]
            if preserve_free_extension and side==free:
                # A lifted skate can follow a small pelvis displacement. Keep
                # the filmed knee bend as the leg approaches full extension.
                target=free_span-shift
                radial=(free_length-np.linalg.norm(target,axis=1))*free_weight
                shift=shift-unit(target)*radial[:,None]
            for bone,rot in zip(chain,planted_leg(original,r,j,p['rest'],side,shift),strict=True):
                local[live,bone]=rot[live]
        _,_,_,com=evaluate_fk(root+move,local,p,p['mount_local_m'])
        return com[:,2]-z0
    if preserve_reach:
        # A near-vertical stance magnifies a vertical adjustment into a
        # larger in-plane reach adjustment. Solve the scalar mass-height
        # equation with a bracket at each source knot.
        lo=np.where(live,-.004,0.);hi=-lo
        for _ in range(5):
            low_value=set_pose(lo);high_value=set_pose(hi)
            missing=live&(low_value*high_value>0)
            if not missing.any():break
            lo[missing]*=2;hi[missing]*=2
        if missing.any():raise ValueError('No continuous mass-height bracket at the filmed stance')
        for _ in range(35):
            mid=.5*(lo+hi);value=set_pose(mid);same=(value*low_value>0)&live
            lo=np.where(same,mid,lo);hi=np.where(same,hi,mid)
        residual=set_pose(.5*(lo+hi))
        if np.max(abs(residual))>.0001:raise ValueError('The stance IK changed branches during the mass-height solve')
    else:
        for _ in range(18):
            residual=set_pose(move[:,2])
            if np.max(abs(residual))<1e-9:break
            move[live,2]-=1.22*residual[live]
    indices=np.arange(0,len(clock),subdivision);assert np.array_equal(clock[indices],knots)
    q=Rotation.from_matrix(local[:,bones].reshape(-1,3,3)).as_quat().reshape(len(t),len(bones),4)
    q=np.where((q*raw[:,bones]).sum(2,keepdims=True)<0,-q,q)
    saved=p['local_quaternion'].copy();saved[np.ix_(native,bones)]=q[indices]
    xyz=p['pelvis_world_m'].copy();xyz[native]+=move[indices]
    update=dict(p,local_quaternion=saved,pelvis_world_m=xyz)
    # The native packet owns positions and poses. Additional knot offsets
    # change only the path or derivative between those exposures.
    base=ProgrammeMotion(update)
    z=base(motion.times[native])['com'][:,2]
    update['pelvis_world_m'][native,2]+=z0[indices]-z
    base=ProgrammeMotion(update);raw_base=base.rot(t)[:,bones]
    q*=np.linalg.norm(raw_base,axis=2,keepdims=True)
    correction=q-raw_base;correction[indices]=0.;correction[~live]=0.
    rate=np.gradient(correction,t,axis=0,edge_order=2);rate[[0,-1]]=0
    zeros=np.zeros((len(t),3))
    update.update(contact_curve_pts=clock,contact_curve_joints=bones,
                  contact_curve_quat_delta=correction,contact_curve_quat_rate=rate,
                  contact_curve_root_delta=zeros.copy(),contact_curve_root_rate=zeros.copy(),
                  contact_curve_roles_sha256=_sha256(roles),contact_curve_reference_sha256=_sha256(path))
    provisional=ProgrammeMotion(update)
    reference_z,reference_v=motion.com_height_velocity(t);new_z,new_v=provisional.com_height_velocity(t)
    dz=reference_z-new_z
    if np.max(abs(dz[indices]))>1e-8:raise RuntimeError('Native support correction changed the fitted mass height')
    dz[indices]=0;dz[[0,-1]]=0
    dv=reference_v-new_v;dv[[0,-1]]=0
    update['contact_curve_root_delta'][:,2]=dz;update['contact_curve_root_rate'][:,2]=dv
    if preserve_reach:
        horizontal=(root+move)[:,:2]-base.xyz(t)[:,:2]
        horizontal[indices]=0;horizontal[~live]=0
        hrate=np.gradient(horizontal,t,axis=0,edge_order=2);hrate[[0,-1]]=0
        update['contact_curve_root_delta'][:,:2]=horizontal;update['contact_curve_root_rate'][:,:2]=hrate
        inner=np.diff(t)[:,None]*np.array([1.e-7,1-1.e-7])+t[:-1,None]
        acc=np.zeros((len(t)-1,2,3))
        for i in range(0,len(inner),96):
            sub=inner[i:i+96].ravel()
            v=motion.com_acceleration(sub)[:,2]-provisional.com_acceleration(sub)[:,2]
            acc[i:i+len(sub)//2,:,2]=v.reshape(-1,2)
        # Horizontal offsets retain their cubic end accelerations.
        from scipy.interpolate import CubicHermiteSpline
        curve=CubicHermiteSpline(t,horizontal,hrate)
        acc[:,:,:2]=curve(inner,2)
        update['contact_curve_root_acceleration']=acc
        if match_midpoint:
            sub=(t[:-1]+t[1:])*.5
            fitted=ProgrammeMotion(update)
            z=np.zeros((len(sub),3))
            z[:,2]=motion(sub)['com'][:,2]-fitted(sub)['com'][:,2]
            update['contact_curve_root_midpoint']=z
    fitted=ProgrammeMotion(update);sample=np.linspace(a,b,round((b-a)*1000)+1)
    rail=fitted(sample)['skates'][:,right,3:,2].min(1)
    dest=path.with_name(version+'.npz');write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'source_clock_continuous_leg_support',parameter_sha256=_sha256(dest),reference=_sha256(path),
        native=len(native),subframe_controls=len(t),minimum_rail_m=float(rail.min()),maximum_rail_m=float(rail.max()),
        preserve_free_extension=preserve_free_extension)
    return dest


def fit(reg, out, path, knees, shoes, version, *, role_file=None, mass_flights=None,
        witnesses=(), support_contact=False, shaped_leg_contact=False, preserve_crossing_route=False):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix

    def T(value):
        return torch.as_tensor(np.asarray(value), device='cuda', dtype=torch.float32)

    record, pts, _, camera = calibration(reg)
    motion = ProgrammeMotion(path)
    packet = motion.packet
    leg, boot = [json.loads(f.read_text(encoding='utf8')) for f in (knees, shoes)]
    if boot['knee_sha256'] != _sha256(knees):
        raise ValueError('Knee and shoe measurements came from different source readings')
    roles=None
    if role_file is not None:
        roles=json.loads(role_file.read_text(encoding='utf8'))
        if (roles['source_sha256']!=leg['source_sha256'] or roles['knee_sha256']!=_sha256(knees)
                or roles['foot_sha256']!=_sha256(shoes)):
            raise ValueError('Different source measurements for the supporting leg')
        for data in (leg,boot):
            for q in data['samples']:
                if q['kind']=='extension':q['names']=[roles['support'],roles['free']]
            data['samples'].extend(roles['samples'])
            data['samples'].sort(key=lambda q:q['pts'])
    source = record['source']['sha256']
    for data in (leg, boot, packet):
        if str(data['source_sha256']) != source:
            raise ValueError('Leg trajectories belong to different films')
        np.testing.assert_array_equal(data['time_base'], packet['time_base'])
    np.testing.assert_array_equal(pts, packet['pts'])
    if str(packet['camera_sha256']) != record['camera']['sha256']:
        raise ValueError('Different camera in photographed leg fit')
    root = packet['pelvis_world_m'].copy()
    result = packet['local_quaternion'].copy()
    changed=np.zeros(len(pts),bool)
    flights=[]
    if mass_flights:
        doc=json.loads(mass_flights.read_text(encoding='utf8'))
        if doc['source_sha256']!=source or str(packet['ballistic_reads_sha256'])!=_sha256(mass_flights):
            raise ValueError('The input motion must have the same source-bracketed airborne fit')
        flights=doc['flights']
    scale = camera.info['metres_per_scene_unit']
    rest = packet['rest']
    for shot, kind in sorted({(q['shot'], q['kind']) for q in leg['samples']}):
        readings = [[q for q in data['samples'] if (q['shot'], q['kind']) == (shot, kind)] for data in (leg, boot)]
        selected = sorted(q['pts'] for q in readings[0])
        a,b = motion.times[np.searchsorted(pts,[selected[0],selected[-1]])]
        ii = np.flatnonzero((motion.times >= a-.24) & (motion.times <= b+.24) & (camera.shot_ids == shot))
        t = motion.times[ii]
        changed[ii]=True
        n = len(t)
        envelope = T(ease(np.minimum(t-t[0], t[-1]-t)/.22))
        state = motion(t)
        joints, global_r, gear = (state[k] for k in ('joints','rotations','skates'))
        original = quat_matrices(packet['local_quaternion'][ii])
        seed=original.copy()
        hip0 = T(joints[:,1:3])
        pelvis = T(joints[:,0])
        native = np.concatenate((joints[:,[4,5]],gear[:,:,:3].mean(2),joints[:,0:1]),axis=1)
        with np.load(path.with_suffix('')/(shot+'.npz')) as z:
            idx = np.searchsorted(z['pts'],pts[ii])
            np.testing.assert_array_equal(z['pts'][idx],pts[ii])
            if str(z['source_sha256'])!=source:
                raise ValueError('Different footage in native projected knees')
            pixels = np.concatenate((z['joint55_uv'][idx][:,[4,5]],z['skate6_uv'][idx][:,:,:3].mean(2),
                                     z['joint55_uv'][idx][:,0:1]),axis=1)
        uv0 = T(pixels)
        named = kind == 'extension'
        target_ankle=joints[:,7:9].copy();target_r=global_r[:,7:9].copy()
        if roles and named:
            seed,target_ankle,target_r=_support_seed(packet,state,original,pixels,camera,ii,t,*readings,scale,bool(witnesses),
                                                     roles if support_contact else None)
        base=T(seed)
        ankle0=T(target_ankle)
        _, jac = camera.with_jacobian(native/scale, ii)
        J = T(jac/scale)
        scan = T(camera.readout_times(ii))[:,None]*(uv0[:,:,1]/1079.-.5).clamp(-.5,.5)
        thigh = T(rest[[4,5]]-rest[[1,2]])
        shin = T(rest[[7,8]]-rest[[4,5]])
        target_boot=target_ankle+np.einsum('tsij,sj->tsi',target_r,packet['mount_local_m'][:,:3].mean(1))
        boot_offset=T(target_boot-target_ankle)
        clear=T((target_ankle[:,:,None]+np.einsum('tsij,skj->tski',target_r,packet['mount_local_m'][:,3:]))[:,:,:,2].min(2))
        if shaped_leg_contact:
            from .programme_world_player import equipment
            shell=equipment(packet)[:,:14]
            shell_z=(target_ankle[:,:,None]+np.einsum('tsij,skj->tski',target_r,shell))[:,:,:,2].min(2)
            minimum=torch.minimum(clear,T(shell_z))
            if named and roles:
                a,b=roles['named_source_s'];support=T(ease((t-a+.04)/.04)*ease((b+.04-t)/.04))
        guide_uv=T(camera.project(target_boot/scale,ii)-camera.project(native[:,2:4]/scale,ii))
        groups = []
        for k,(samples,field) in enumerate(zip(readings,('uv','boot_centres'),strict=True)):
            orders=(('right','left'),()) if roles and named else (('left','right'),) if named else ((),)
            for order in orders:
                listed=[q for q in samples if (not roles or not named or tuple(q['names'])==order)]
                if not listed:continue
                targets = _targets(listed,field,t,pts[ii],bool(order),pixels[:,4])
                for count in (1,2):
                    same = [(i,x,w) for i,x,w in targets if len(x)==count]
                    if same:
                        indices,target,weight = zip(*same)
                        groups.append((k, list(indices), T(target), T(weight), order))
        ctrl = torch.nn.Parameter(torch.zeros((n,12),device='cuda'))
        hinge_axis = T([1.,0.,0.])
        vertical = T([0.,0.,1.])
        align=np.zeros((n,3));align[:,2]=1.
        for event in flights:
            off,on=event['off'][1],event['on'][0]
            align[:,:2]=np.maximum(align[:,:2],(ease((t-off+.09)/.09)*ease((on+.09-t)/.09))[:,None])
        mass_mask=T(align)
        mass_ids=packet['mass_ids'];weights=packet['mass_fraction']
        m=np.bincount(mass_ids,weights,minlength=len(rest))
        mass_offset=np.zeros((len(rest),3));np.add.at(mass_offset,mass_ids,weights[:,None]*packet['mass_offsets'])
        if mass_flights:
            # Pelvis, hips and knees rotate. Ankles carry their feet and
            # rigid mounts. The torso preserves its global orientation.
            toe_mass=m[[10,11]]
            foot_offset=mass_offset[7:9]+toe_mass[:,None]*(rest[[10,11]]-rest[[7,8]])
            toe_lever=np.einsum('tsij,sj->tsi',original[:,10:12],mass_offset[10:12])
            ankle_offset=T(foot_offset[None]+toe_lever)
            upper_mass=float(1-m[[0,1,2,4,5,7,8,10,11]].sum())
            rest_spine=T(rest[3]-rest[0])
            def mass_shift(dp,pelvis_r,hip,upper,knee,lower,ankle):
                dr=pelvis_r-T(global_r[:,0])
                delta=(dp+(dr@rest_spine))*upper_mass+dp*m[0]+dr@T(mass_offset[0])
                for location,orientation,bones in ((hip,upper,[1,2]),(knee,lower,[4,5])):
                    offsets=((orientation-T(global_r[:,bones]))@T(mass_offset[bones])[:,:,None]).squeeze(-1)
                    delta+=((location-T(joints[:,bones]))*T(m[bones])[None,:,None]+offsets).sum(1)
                delta+=((ankle-T(joints[:,7:9]))*T(m[7:9]+toe_mass)[None,:,None]).sum(1)
                delta+=((T(target_r-global_r[:,7:9])@ankle_offset[:,:,:,None]).squeeze(-1)).sum(1)
                return delta
        materials=[]
        sections=[(T(c),T(b)) for c,b in _leg_sections(packet)] if shaped_leg_contact else []
        if witnesses:
            from .programme_interior_repair import skin_points
            def I(a):return torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.long)
            for wr in witnesses:
                with np.load(wr.with_suffix('')/'surface_interior.npz') as z:
                    if str(z['parameter_sha256'])!=_sha256(wr):
                        raise ValueError('Wrong posed surface evidence for knee trajectory')
                    use=np.where((z['frames']>=ii[0])&(z['frames']<=ii[-1])&(z['gap']<-.013))[0]
                    if not len(use):continue
                    rows=z['frames'][use]-ii[0]
                    evaluate=skin_points(packet,original,rows,z['material'][use],z['barycentric'][use],T,I)
                    bones=z['joint'][use,1]
                    route=None
                    if preserve_crossing_route and not named:
                        # The original registered jump puts these materials on
                        # a known continuous branch with limited penetration.
                        # Preserve the side of that approach as photographed
                        # knees move in projection. The closing normal alone
                        # can point out through the far side of the other leg.
                        with torch.no_grad():
                            ref=evaluate(T(joints),T(global_r),T(original));gap=ref[:,0]-ref[:,1]
                            length=gap.norm(dim=1)
                            axis=(T(global_r[rows,bones].swapaxes(-1,-2))@gap[:,:,None]).squeeze(-1)/length[:,None].clamp_min(.0001)
                            route=(axis,(.64*length-.004).clamp(0,.052),((length>.016)&(length<.26)).float())
                    materials.append((evaluate,I(rows),I(bones),T(z['normal'][use]),route))

        def pose():
            v = envelope[:,None]*ctrl
            dp = v[:,:3]
            turn = axis_angle_to_matrix(v[:,3:4]*vertical)
            pelvis_r = turn@base[:,0]
            hip = pelvis[:,None]+dp[:,None]+(turn[:,None]@(hip0-pelvis[:,None])[:,:,:,None]).squeeze(-1)
            local_hip = base[:,1:3]@axis_angle_to_matrix(v[:,4:10].reshape(n,2,3))
            upper = pelvis_r[:,None]@local_hip
            local_knee = base[:,4:6]@axis_angle_to_matrix(v[:,10:,None]*hinge_axis)
            lower = upper@local_knee
            knee = hip+(upper@thigh[:,:,None]).squeeze(-1)
            ankle = knee+(lower@shin[:,:,None]).squeeze(-1)
            if mass_flights:
                compensation=mass_shift(dp,pelvis_r,hip,upper,knee,lower,ankle)*mass_mask
                dp=dp-compensation;knee=knee-compensation[:,None];ankle=ankle-compensation[:,None]
            delta = torch.cat((knee-T(native[:,:2]),ankle+boot_offset-T(native[:,2:4]),dp[:,None]),1)
            row_delta=delta+torch.gradient(delta,spacing=(float(np.median(np.diff(t))),),dim=0)[0]*scan[:,:,None]
            uv = uv0+(J@row_delta[:,:,:,None]).squeeze(-1)
            boot_r = lower.transpose(-1,-2)@T(target_r)
            contact_loss=v.sum()*0
            if sections:
                centres=[];sections_world=[]
                real_hip=hip-(compensation[:,None] if mass_flights else 0)
                for (c,b),location,rotation in zip(sections,(real_hip,knee),(upper,lower),strict=True):
                    centres.append(location[:,:,None]+(rotation[:,:,None]@c[:,:,:,None]).squeeze(-1))
                    sections_world.append(rotation[:,:,None]@b)
                c=torch.cat(centres,2);b=torch.cat(sections_world,2)
                vec=c[:,0,:,None]-c[:,1,None,:];distance=vec.norm(dim=3).clamp_min(.0001)
                direction=(vec/distance[:,:,:,None])[:,:,:,None,:]
                l=(direction@b[:,0,:,None]).squeeze(-2).norm(dim=3)
                rr=(direction@b[:,1,None,:]).squeeze(-2).norm(dim=3)
                intrude=torch.relu(l+rr-distance-.002)
                peak=intrude.amax(dim=(1,2))
                contact_loss+=2.5*(peak/.007).square().mean()+1.6*(torch.topk(peak,min(6,len(peak))).values/.008).square().mean()
            if materials:
                # Shared translation cancels in contact distances. Keep the
                # same origin for all joints including the preserved torso.
                spine=dp+(pelvis_r-T(global_r[:,0]))@T(rest[3]-rest[0])
                pos=T(joints)+spine[:,None];axes=T(global_r).clone();local=T(original).clone()
                pos[:,0]=pelvis+dp;pos[:,1:3]=hip-(compensation[:,None] if mass_flights else 0)
                pos[:,4:6]=knee;pos[:,7:9]=ankle
                pos[:,10:12]=ankle+(T(target_r)@T(rest[10:12]-rest[7:9])[:,:,None]).squeeze(-1)
                axes[:,0]=pelvis_r;axes[:,1:3]=upper;axes[:,4:6]=lower;axes[:,7:9]=T(target_r)
                axes[:,10:12]=T(target_r)@T(original[:,10:12])
                local[:,0]=pelvis_r;local[:,1:3]=local_hip;local[:,4:6]=local_knee
                local[:,7:9]=boot_r;local[:,3]=pelvis_r.transpose(-1,-2)@T(global_r[:,3])
                for evaluate,index,bone,normal,route in materials:
                    pts3=evaluate(pos,axes,local);direction=(axes[index,bone]@normal[:,:,None]).squeeze(-1)
                    displacement=pts3[:,0]-pts3[:,1];distance=(displacement*direction).sum(1)
                    tangent=(displacement-distance[:,None]*direction).norm(dim=1)
                    weight=torch.exp(-.5*(tangent.detach()/.050)**2)
                    penalty=weight*(torch.relu(.003-distance)/.008).square()
                    contact_loss+=penalty.mean()+.35*torch.topk(penalty,min(8,len(penalty))).values.mean()
                    if route is not None:
                        axis,needed,good=route
                        old_direction=(axes[index,bone]@axis[:,:,None]).squeeze(-1)
                        deficit=torch.relu(needed-(displacement*old_direction).sum(1))
                        cost=good*(deficit/.007).square()
                        contact_loss+=1.5*cost.mean()+.7*torch.topk(cost,min(8,len(cost))).values.mean()
            return v,uv,delta,local_hip,local_knee,boot_r,pelvis_r,ankle,dp,contact_loss

        optimizer = torch.optim.Adam([ctrl], lr=.025)
        for iteration in range(310):
            v,uv,delta,local_hip,local_knee,boot_r,_,ankle,_,contact_loss = pose()
            source_loss = v.sum()*0
            for k,ix,target,weight,order in groups:
                pred=uv[ix,2*k:2*k+2]
                if order and order[0]=='right':pred=pred.flip(1)
                count=target.shape[1]
                squared=(pred[:,:count]-target).square().sum(-1).mean(-1)
                if not order:
                    opposite=(pred.flip(1)[:,:count]-target).square().sum(-1).mean(-1)
                    squared=torch.minimum(squared,opposite)
                source_loss+=((torch.sqrt(1+squared/(5. if k==0 else 4.)**2)-1)*weight).sum()/len(t)
            diff = uv-uv0
            change = ankle-ankle0
            planted = (clear.abs()<.025).float()
            flex = torch.atan2(local_knee[:,:,2,1],local_knee[:,:,1,1])
            # The shin can bend and turn while the filmed steel retains its
            # orientation. A near-grounded blade keeps its vertical contact.
            loss=17*source_loss+1.8*(diff[:,4]/4.).square().mean()+.30*((diff[:,2:4]-guide_uv)/10.).square().mean()
            loss+=.50*(v[:,:3]/.13).square().mean()+.35*(v[:,3]/.49).square().mean()
            loss+=.23*(v[:,4:10]/.52).square().mean()+.55*(v[:,10:]/.50).square().mean()
            loss+=.44*((boot_r-base[:,7:9])/.34).square().mean()
            loss+=2*(torch.relu(-.035-flex)/.025).square().mean()+2*(torch.relu(flex-2.92)/.035).square().mean()
            loss+=(planted*(change[:,:,2]/.0028).square()).mean()+.6*(change[:,:,2]/.045).square().mean()
            if shaped_leg_contact:
                height=minimum+change[:,:,2]
                loss+=3*(torch.relu(.0004-height)/.0015).square().mean()
                if named and roles:
                    side=int(roles['support']=='right')
                    loss+=5*(support*((clear[:,side]+change[:,side,2])/.0015).square()).mean()
            loss+=.35*(change/.11).square().mean()+.38*(torch.diff(v,dim=0)/.11).square().mean()
            loss+=.7*(torch.diff(v,n=2,dim=0)/.040).square().mean()
            loss+=.7*(torch.diff(delta,n=2,dim=0)/.009).square().mean()
            if mass_flights:
                for local in (local_hip,local_knee,boot_r):
                    relative=local[:-1].transpose(-1,-2)@local[1:]
                    step=(relative-torch.eye(3,device='cuda')).square().sum((2,3))
                    loss+=1.5*(torch.relu(step-.25)**2).mean()+.50*(torch.diff(relative,dim=0)/.18).square().mean()
            if witnesses:
                # Smooth the absolute moving material as well as the change
                # from its seed, including camera-depth motion between reads.
                world=delta[:,:4]+T(native[:,:4])
                accel=torch.diff(world,n=2,dim=0)
                length=accel.norm(dim=2)
                scale2=.016 if not named else .009
                loss+=(accel/scale2).square().mean()+2*(torch.relu(length-.024)/.012).square().mean()
                loss+=1.25*contact_loss
            optimizer.zero_grad();loss.backward();optimizer.step()
            if iteration in (150,225,275):
                optimizer.param_groups[0]['lr']*=.52
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite photographed knee fit')
        solved=pose();v=solved[0].detach().cpu().numpy().astype(float)
        root[ii]+=solved[-2].detach().cpu().numpy().astype(float)
        # Compose the same products in double precision. Preserve each boot's
        # global orientation and the established upper-body turn.
        turn=Rotation.from_rotvec(v[:,3:4]*[0.,0.,1.]).as_matrix()
        new=original.copy()
        new[:,0]=turn@original[:,0]
        new[:,3]=new[:,0].swapaxes(-1,-2)@global_r[:,3]
        new[:,1:3]=seed[:,1:3]@Rotation.from_rotvec(v[:,4:10].reshape(-1,3)).as_matrix().reshape(n,2,3,3)
        new[:,4:6]=seed[:,4:6]@Rotation.from_rotvec((v[:,10:,None]*[1.,0.,0.]).reshape(-1,3)).as_matrix().reshape(n,2,3,3)
        new[:,7:9]=(new[:,0,None]@new[:,1:3]@new[:,4:6]).swapaxes(-1,-2)@target_r
        q=make_quat(new)
        result[ii]=np.where((q*result[ii]).sum(2,keepdims=True)<0,-q,q)
    result[1:]*=np.cumprod(np.where((result[1:]*result[:-1]).sum(2)<0,-1.,1.),axis=0)[:,:,None]
    dest=path.with_name(version+'.npz')
    binding={'knee_roles_sha256':_sha256(role_file)} if roles else {}
    update=dict(packet,**binding,pelvis_world_m=root,local_quaternion=result,
                knee_path_sha256=_sha256(knees),knee_boot_reads_sha256=_sha256(shoes))
    if mass_flights:
        _match_mass_height(motion,update,changed)
        update['knee_mass_reference_sha256']=_sha256(path)
    write_packet(dest,**update)
    with np.load(path.with_name(path.stem+'_phase.npz')) as phase:
        write_packet(dest.with_name(version+'_phase.npz'),**dict(phase))
    log(out,'photographed_knee_paths',source_sha256=source,reference=_sha256(path),
        parameter_sha256=_sha256(dest),knee_path_sha256=_sha256(knees),knee_boot_reads_sha256=_sha256(shoes))
    return dest
